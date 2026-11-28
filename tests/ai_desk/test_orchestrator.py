"""
tests/ai_desk/test_orchestrator.py
Comprehensive tests for AI Trading Desk Orchestrator:
- Multi-agent deliberation pipeline
- Sizing multiplier resolution (1.0x, 0.5x, 0.0x)
- Shadow mode vs live mode behavior
- Fail-open vs fail-closed fallback handling
- Atomic desk_feed.json generation and typing indicators
"""
from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.ai_desk.schemas import (
    CandidateSignal,
    MarketContext,
    CandleSummary,
    ManfredPitch,
    EntryPlan,
    KishoreReview,
    JinoVerdict,
    Citation,
)
from src.ai_desk.orchestrator import (
    atomic_write_json,
    build_desk_feed_data,
    flush_feed,
    deliberate_candidate_signal,
)
from src.ai_desk.shadow import init_ai_desk_db


class TestOrchestrator(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.feed_path = os.path.join(self.tmp_dir.name, "desk_feed.json")

        self.con = sqlite3.connect(":memory:")
        init_ai_desk_db(self.con)
        self.con.execute("""
            CREATE TABLE trades (
                id INTEGER PRIMARY KEY,
                symbol TEXT,
                side TEXT,
                entry_price REAL,
                shares REAL,
                pnl REAL,
                status TEXT,
                exit_ts INTEGER
            )
        """)
        self.con.execute("""
            CREATE TABLE market_candles (
                symbol TEXT,
                ts INTEGER,
                close REAL
            )
        """)

        self.signal = CandidateSignal(
            symbol="BTC/USDT",
            strategy="breakout",
            side="LONG",
            entry_price=90000.0,
            stop=87000.0,
            target=97500.0,
            risk_reward=2.5,
            atr=1200.0,
            timeframe="1h",
            timestamp=1700000000000,
        )

        self.context = MarketContext(
            btc_regime="BULLISH",
            btc_regime_reason="EMA20 > EMA50",
            last_20_candles=[CandleSummary(ts=1700000000000, open=89500, high=90200, low=89400, close=90000, volume=500)],
            open_positions=[],
            current_equity=1000.0,
            available_cash=1000.0,
            directional_exposure={"LONG": 0, "SHORT": 0},
        )

        self.cfg = SimpleNamespace(
            ai_desk_enabled=True,
            ai_desk_mode="shadow",
            ai_fail_open=True,
            start_equity=1000.0,
            boss_max_weekly_loss_pct=0.05,
            desk_feed_path=self.feed_path,
            model_manfred="gemini-3.5-flash-lite",
            model_kishore="gemini-3.5-flash-lite",
            model_jino="gemini-4-hydrogen",
            gemini_api_key="mock-key",
        )

    def tearDown(self):
        self.con.close()
        self.tmp_dir.cleanup()

    def test_ai_desk_disabled(self):
        self.cfg.ai_desk_enabled = False
        action, mult, res = deliberate_candidate_signal(
            cfg=self.cfg,
            con=self.con,
            signal=self.signal,
            context=self.context,
        )
        self.assertEqual(action, "EXECUTE")
        self.assertEqual(mult, 1.0)
        self.assertEqual(res["status"], "disabled")

    def test_atomic_write_json_and_flush_feed(self):
        atomic_write_json(self.feed_path, {"test": 123})
        self.assertTrue(os.path.exists(self.feed_path))
        with open(self.feed_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["test"], 123)

        flush_feed(self.con, self.feed_path, active_agent="Manfred")
        with open(self.feed_path, "r", encoding="utf-8") as f:
            feed = json.load(f)
        self.assertEqual(feed["active_agent"], "Manfred")
        self.assertIn("recent_sessions", feed)

    @patch("src.ai_desk.agents.manfred.pitch_signal")
    @patch("src.ai_desk.agents.kishore.review_pitch")
    @patch("src.ai_desk.agents.jino.evaluate_catalysts")
    def test_unanimous_execute_in_shadow_mode(self, mock_jino, mock_kishore, mock_manfred):
        mock_manfred.return_value = (
            ManfredPitch(
                thesis="Clean breakout",
                technical_observations=["Strong volume"],
                entry_plan=EntryPlan(entry=90000, stop=87000, target=97500, risk_reward=2.5, horizon_bars=24),
                confidence=0.9,
                pitch_verdict="PITCH",
            ),
            "Manfred thinking",
            100, 50,
        )
        mock_kishore.return_value = (
            KishoreReview(
                verdict="APPROVE",
                sizing_multiplier=1.0,
                critique="Risk is contained.",
                risk_flags=[],
                recommended_action="Execute full size.",
            ),
            "Kishore thinking",
            120, 60,
        )
        mock_jino.return_value = (
            JinoVerdict(
                verdict="EXECUTE",
                catalyst_summary="Macro conditions calm.",
                sentiment="BULLISH",
                risk_event_detected=False,
                veto_reason=None,
                citations=[Citation(title="BTC News", url="https://btc.com", snippet="All clear")],
            ),
            "Jino thinking",
            [Citation(title="BTC News", url="https://btc.com", snippet="All clear")],
            150, 70,
        )

        mock_client = MagicMock()
        action, mult, res = deliberate_candidate_signal(
            cfg=self.cfg,
            con=self.con,
            signal=self.signal,
            context=self.context,
            client=mock_client,
            hypothetical_shares=0.01,
        )

        self.assertEqual(action, "EXECUTE")
        self.assertEqual(mult, 1.0)
        self.assertEqual(res["final_action"], "EXECUTE")

        # Verify desk_sessions and desk_messages DB entries
        s_row = self.con.execute("SELECT final_action, sizing_multiplier, status FROM desk_sessions").fetchone()
        self.assertEqual(s_row[0], "EXECUTE")
        self.assertEqual(s_row[1], 1.0)
        self.assertEqual(s_row[2], "completed")

        msg_count = self.con.execute("SELECT count(*) FROM desk_messages").fetchone()[0]
        self.assertEqual(msg_count, 3)

        # In shadow mode, shadow_trades row is also recorded for all completed sessions
        st_count = self.con.execute("SELECT count(*) FROM shadow_trades").fetchone()[0]
        self.assertEqual(st_count, 1)

    @patch("src.ai_desk.agents.manfred.pitch_signal")
    @patch("src.ai_desk.agents.kishore.review_pitch")
    @patch("src.ai_desk.agents.jino.evaluate_catalysts")
    def test_kishore_reduce_shadow_vs_live(self, mock_jino, mock_kishore, mock_manfred):
        mock_manfred.return_value = (
            ManfredPitch(
                thesis="Breakout",
                technical_observations=["Obs"],
                entry_plan=EntryPlan(entry=90000, stop=87000, target=97500, risk_reward=2.5, horizon_bars=24),
                confidence=0.8,
                pitch_verdict="PITCH",
            ),
            None, 100, 50,
        )
        mock_kishore.return_value = (
            KishoreReview(
                verdict="REDUCE",
                sizing_multiplier=0.5,
                critique="Choppy regime.",
                risk_flags=["Chop"],
                recommended_action="Size down.",
            ),
            None, 100, 50,
        )
        mock_jino.return_value = (
            JinoVerdict(
                verdict="EXECUTE",
                catalyst_summary="Neutral.",
                sentiment="NEUTRAL",
                risk_event_detected=False,
                veto_reason=None,
                citations=[],
            ),
            None, [], 100, 50,
        )

        mock_client = MagicMock()

        # In shadow mode: returns EXECUTE 1.0x so live trading is unaffected
        self.cfg.ai_desk_mode = "shadow"
        action, mult, res = deliberate_candidate_signal(
            cfg=self.cfg, con=self.con, signal=self.signal, context=self.context, client=mock_client,
        )
        self.assertEqual(action, "EXECUTE")
        self.assertEqual(mult, 1.0)
        self.assertEqual(res["final_action"], "REDUCE")
        self.assertEqual(res["sizing_multiplier"], 0.5)

        # In live mode: returns REDUCE 0.5x even when invoked within the same millisecond
        self.cfg.ai_desk_mode = "live"
        action2, mult2, res2 = deliberate_candidate_signal(
            cfg=self.cfg, con=self.con, signal=self.signal, context=self.context, client=mock_client,
        )
        self.assertEqual(action2, "REDUCE")
        self.assertEqual(mult2, 0.5)
        self.assertNotEqual(res["session_id"], res2["session_id"])

    @patch("src.ai_desk.agents.manfred.pitch_signal")
    @patch("src.ai_desk.agents.kishore.review_pitch")
    @patch("src.ai_desk.agents.jino.evaluate_catalysts")
    def test_jino_veto_shadow_vs_live(self, mock_jino, mock_kishore, mock_manfred):
        mock_manfred.return_value = (
            ManfredPitch(
                thesis="Breakout",
                technical_observations=["Obs"],
                entry_plan=EntryPlan(entry=90000, stop=87000, target=97500, risk_reward=2.5, horizon_bars=24),
                confidence=0.8,
                pitch_verdict="PITCH",
            ),
            None, 100, 50,
        )
        mock_kishore.return_value = (
            KishoreReview(
                verdict="APPROVE",
                sizing_multiplier=1.0,
                critique="Looks okay.",
                risk_flags=[],
                recommended_action="Execute.",
            ),
            None, 100, 50,
        )
        mock_jino.return_value = (
            JinoVerdict(
                verdict="VETO",
                catalyst_summary="Exchange hack just reported.",
                sentiment="BEARISH",
                risk_event_detected=True,
                veto_reason="Breaking news: major exchange exploit underway.",
                citations=[Citation(title="Hack Alert", url="https://sec.com", snippet="Breach")],
            ),
            None, [Citation(title="Hack Alert", url="https://sec.com", snippet="Breach")], 100, 50,
        )

        mock_client = MagicMock()

        # In shadow mode: returns EXECUTE 1.0x to live caller, logs VETO in DB
        self.cfg.ai_desk_mode = "shadow"
        action, mult, res = deliberate_candidate_signal(
            cfg=self.cfg, con=self.con, signal=self.signal, context=self.context, client=mock_client,
        )
        self.assertEqual(action, "EXECUTE")
        self.assertEqual(mult, 1.0)
        self.assertEqual(res["final_action"], "VETO")

        # In live mode: returns VETO 0.0x to block live execution
        self.cfg.ai_desk_mode = "live"
        action, mult, res = deliberate_candidate_signal(
            cfg=self.cfg, con=self.con, signal=self.signal, context=self.context, client=mock_client,
        )
        self.assertEqual(action, "VETO")
        self.assertEqual(mult, 0.0)

    @patch("src.ai_desk.agents.manfred.pitch_signal")
    def test_fail_open_and_fail_closed_error_handling(self, mock_manfred):
        mock_manfred.side_effect = Exception("Google GenAI Connection Timeout")
        mock_client = MagicMock()

        # Case 1: Fail-open enabled (default)
        self.cfg.ai_fail_open = True
        action, mult, res = deliberate_candidate_signal(
            cfg=self.cfg, con=self.con, signal=self.signal, context=self.context, client=mock_client,
        )
        self.assertEqual(action, "FALLBACK_EXECUTE")
        self.assertEqual(mult, 1.0)
        self.assertEqual(res["status"], "fallback")

        # Verify fallback session stored
        row = self.con.execute("SELECT status, final_action FROM desk_sessions WHERE status='fallback'").fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(row[1], "FALLBACK_EXECUTE")

        # Case 2: Fail-closed (fail_open = False)
        self.cfg.ai_fail_open = False
        action, mult, res = deliberate_candidate_signal(
            cfg=self.cfg, con=self.con, signal=self.signal, context=self.context, client=mock_client,
        )
        self.assertEqual(action, "ERROR_BLOCKED")
        self.assertEqual(mult, 0.0)
        self.assertEqual(res["status"], "error")


if __name__ == "__main__":
    unittest.main()
