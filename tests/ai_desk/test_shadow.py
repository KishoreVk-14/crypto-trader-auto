"""
tests/ai_desk/test_shadow.py
Unit tests for counterfactual shadow trade tracking engine:
- SQLite table migrations & idempotency
- Shadow trade record insertion
- Replay and evaluation of open shadow trades via simulate_exit()
- Exact dollar Value Added calculations for VETOED and REDUCED setups
"""
from __future__ import annotations

import sqlite3
import time
import unittest
from types import SimpleNamespace
import pandas as pd

from src.ai_desk.shadow import (
    init_ai_desk_db,
    record_shadow_trade,
    update_shadow_trades,
)


class TestShadowTrading(unittest.TestCase):
    def setUp(self):
        self.con = sqlite3.connect(":memory:")
        init_ai_desk_db(self.con)
        self.cfg = SimpleNamespace(
            fee=0.0005,
            slippage=0.0010,
        )

    def tearDown(self):
        self.con.close()

    def test_init_db_idempotency(self):
        # Running init_ai_desk_db a second time should not throw
        init_ai_desk_db(self.con)
        cur = self.con.cursor()
        tables = [
            r[0] for r in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        ]
        self.assertIn("desk_sessions", tables)
        self.assertIn("desk_messages", tables)
        self.assertIn("shadow_trades", tables)
        self.assertIn("boss_reports", tables)

    def test_record_shadow_trade(self):
        st_id = record_shadow_trade(
            con=self.con,
            session_id="sess_123",
            symbol="ETH/USDT",
            strategy="breakout",
            side="LONG",
            entry_ts=1700000000000,
            entry_price=2500.0,
            stop=2400.0,
            target=2750.0,
            shares=0.5,
            vetoed_by="kishore",
            action_taken="VETOED",
        )
        self.assertGreater(st_id, 0)
        row = self.con.execute("SELECT symbol, vetoed_by, status FROM shadow_trades WHERE id=?", (st_id,)).fetchone()
        self.assertEqual(row[0], "ETH/USDT")
        self.assertEqual(row[1], "kishore")
        self.assertEqual(row[2], "open")

    def test_update_shadow_trades_vetoed_loss_saves_money(self):
        # Trade: Entry 100, Stop 95, Target 115, 1 share
        # When price hits stop at 95, loss is approx -5.0 plus fees (-0.30) = -5.30
        # Because it was VETOED, Kishore/Jino saved $5.30 -> counterfactual_value = +5.30
        st_id = record_shadow_trade(
            con=self.con,
            session_id="sess_loss",
            symbol="TEST/USDT",
            strategy="breakout",
            side="LONG",
            entry_ts=1000,
            entry_price=100.0,
            stop=95.0,
            target=115.0,
            shares=1.0,
            vetoed_by="kishore",
            action_taken="VETOED",
        )

        # Mock candles: bar 1 at 1000 (entry), bar 2 at 2000 (drops to 94, hitting stop at 95)
        df = pd.DataFrame([
            {"ts": 1000, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 10.0},
            {"ts": 2000, "open": 99.0, "high": 99.5, "low": 94.0, "close": 94.5, "volume": 20.0},
        ])

        # Mock simulate_exit function
        def mock_simulate_exit(sub_df, trade, cfg, as_of_ts=None):
            return {
                "closed": True,
                "exit_ts": 2000,
                "exit_price": 95.0,
                "reason": "stop",
            }

        closed = update_shadow_trades(
            con=self.con,
            cfg=self.cfg,
            market_data={"TEST/USDT": df},
            simulate_exit_fn=mock_simulate_exit,
        )

        self.assertEqual(len(closed), 1)
        res = closed[0]
        self.assertEqual(res["id"], st_id)
        self.assertEqual(res["status"], "closed")
        self.assertLess(res["pnl"], 0.0)  # Negative P&L
        self.assertGreater(res["counterfactual_value"], 0.0)  # Positive saved dollars!
        self.assertAlmostEqual(res["counterfactual_value"], abs(res["pnl"]))

        # Verify DB updated
        row = self.con.execute("SELECT status, pnl, counterfactual_value FROM shadow_trades WHERE id=?", (st_id,)).fetchone()
        self.assertEqual(row[0], "closed")
        self.assertAlmostEqual(row[1], res["pnl"])
        self.assertAlmostEqual(row[2], res["counterfactual_value"])

    def test_update_shadow_trades_vetoed_win_misses_money(self):
        # Trade: Entry 100, Stop 95, Target 115, 1 share
        # Hits target at 115 -> net P&L ≈ +15.0 - fees (+14.67)
        # Because it was VETOED, counterfactual_value is -14.67 (missed profit)
        st_id = record_shadow_trade(
            con=self.con,
            session_id="sess_win",
            symbol="TEST/USDT",
            strategy="breakout",
            side="LONG",
            entry_ts=1000,
            entry_price=100.0,
            stop=95.0,
            target=115.0,
            shares=1.0,
            vetoed_by="jino",
            action_taken="VETOED",
        )

        df = pd.DataFrame([
            {"ts": 1000, "open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "volume": 10.0},
            {"ts": 2000, "open": 101.0, "high": 116.0, "low": 100.5, "close": 115.5, "volume": 20.0},
        ])

        def mock_simulate_exit(sub_df, trade, cfg, as_of_ts=None):
            return {
                "closed": True,
                "exit_ts": 2000,
                "exit_price": 115.0,
                "reason": "target",
            }

        closed = update_shadow_trades(
            con=self.con,
            cfg=self.cfg,
            market_data={"TEST/USDT": df},
            simulate_exit_fn=mock_simulate_exit,
        )

        self.assertEqual(len(closed), 1)
        res = closed[0]
        self.assertGreater(res["pnl"], 0.0)  # Profitable trade
        self.assertLess(res["counterfactual_value"], 0.0)  # Missed profit is negative
        self.assertAlmostEqual(res["counterfactual_value"], -res["pnl"])

    def test_update_shadow_trades_reduced_half_saved(self):
        # Trade: Action REDUCED (0.5x size)
        # Hits stop: loss is -5.30
        # Saved half of it: counterfactual_value = +0.5 * 5.30 = +2.65
        st_id = record_shadow_trade(
            con=self.con,
            session_id="sess_reduced",
            symbol="TEST/USDT",
            strategy="breakout",
            side="LONG",
            entry_ts=1000,
            entry_price=100.0,
            stop=95.0,
            target=115.0,
            shares=1.0,
            vetoed_by="kishore",
            action_taken="REDUCED",
        )

        df = pd.DataFrame([
            {"ts": 1000, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 10.0},
            {"ts": 2000, "open": 99.0, "high": 99.5, "low": 94.0, "close": 94.5, "volume": 20.0},
        ])

        def mock_simulate_exit(sub_df, trade, cfg, as_of_ts=None):
            return {
                "closed": True,
                "exit_ts": 2000,
                "exit_price": 95.0,
                "reason": "stop",
            }

        closed = update_shadow_trades(
            con=self.con,
            cfg=self.cfg,
            market_data={"TEST/USDT": df},
            simulate_exit_fn=mock_simulate_exit,
        )

        self.assertEqual(len(closed), 1)
        res = closed[0]
        self.assertAlmostEqual(res["counterfactual_value"], 0.5 * abs(res["pnl"]))


if __name__ == "__main__":
    unittest.main()
