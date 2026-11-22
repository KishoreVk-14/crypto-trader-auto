import unittest
import pandas as pd
import numpy as np
import tempfile
from pathlib import Path
from types import SimpleNamespace

import paper_trader as pt


class ExitImprovementsTests(unittest.TestCase):
    def setUp(self):
        self.cfg_base = pt.Config(exit_be_r=1.2, exit_trail_r=0.0)

    def test_long_breakeven_at_1_0r_includes_fees(self):
        # Entry: 100.0, Stop: 90.0 (Risk = 10.0). Target: 130.0.
        # Fee buffer = 100 * (2 * 0.001 + 0.0005) = 0.25.
        # Candle 1: High reaches 110.5 (>= 1.0R profit). Low stays at 99.0.
        # Candle 2: Dips to 100.1 -> Stop should be at 100.25 (BE + fee buffer), so it triggers STOP.
        candles = pd.DataFrame([
            {"ts": 1000, "open": 100.0, "high": 110.5, "low": 99.0, "close": 105.0, "volume": 100.0},
            {"ts": 2000, "open": 105.0, "high": 106.0, "low": 100.0, "close": 101.0, "volume": 100.0},
        ])
        cfg_1_0r = pt.replace(self.cfg_base, exit_be_r=1.0)
        res = pt.simulate_exit("LONG", 100.0, 90.0, 130.0, 1.0, 0.10, 10.0, candles, cfg_1_0r)
        
        self.assertIsNotNone(res)
        self.assertEqual(res["exit_reason"], "STOP")
        self.assertGreater(res["exit_price"], 100.0) # Closed above entry (breakeven + fees)
        self.assertAlmostEqual(res["cur_stop"], 100.0 + 100.0 * 0.0025, places=4)

    def test_short_breakeven_at_1_0r_includes_fees(self):
        # Short Entry: 100.0, Stop: 110.0 (Risk = 10.0). Target: 70.0.
        # Fee buffer = 0.25.
        # Candle 1: Low reaches 89.5 (>= 1.0R profit).
        # Stop should ratchet down to 100 - 0.25 = 99.75.
        candles = pd.DataFrame([
            {"ts": 1000, "open": 100.0, "high": 101.0, "low": 89.5, "close": 92.0, "volume": 100.0},
            {"ts": 2000, "open": 92.0, "high": 100.0, "low": 91.0, "close": 98.0, "volume": 100.0},
        ])
        cfg_1_0r = pt.replace(self.cfg_base, exit_be_r=1.0)
        res = pt.simulate_exit("SHORT", 100.0, 110.0, 70.0, 1.0, 0.10, 10.0, candles, cfg_1_0r)
        
        self.assertIsNotNone(res)
        self.assertEqual(res["exit_reason"], "STOP")
        self.assertLess(res["exit_price"], 100.0)
        self.assertAlmostEqual(res["cur_stop"], 100.0 - 100.0 * 0.0025, places=4)

    def test_atr_trailing_activates_at_1_8r_and_never_loosens(self):
        # Long Entry: 100.0, Stop: 90.0 (Risk = 10.0). Target: 140.0.
        # Candle 1: High 119.0 (1.9R profit >= 1.8R). Close 118.0, ATR = 2.0.
        # Trailing stop with mult 1.5: 118.0 - 1.5 * 2.0 = 115.0.
        # Candle 2: High 120.0, Close 114.0 (pullback), ATR = 3.0.
        # Raw trail calculation: 114.0 - 1.5 * 3.0 = 109.5.
        # Stop MUST NEVER LOOSEN: cur_stop must remain >= 115.0!
        candles = pd.DataFrame([
            {"ts": 1000, "open": 100.0, "high": 119.0, "low": 99.0, "close": 118.0, "volume": 100.0, "atr": 2.0},
            {"ts": 2000, "open": 118.0, "high": 120.0, "low": 113.0, "close": 114.0, "volume": 100.0, "atr": 3.0},
        ])
        cfg_trail = pt.replace(self.cfg_base, exit_be_r=1.2, exit_trail_r=1.8, exit_trail_atr_mult=1.5)
        stop_state = {}
        res = pt.simulate_exit("LONG", 100.0, 90.0, 140.0, 1.0, 0.10, 10.0, candles, cfg_trail, stop_state=stop_state)
        
        # In candle 2, low 113.0 hits cur_stop (115.0) -> Exits at STOP!
        self.assertIsNotNone(res)
        self.assertEqual(res["exit_reason"], "STOP")
        self.assertAlmostEqual(res["cur_stop"], 115.0, places=4)

    def test_short_atr_trailing_activates_and_never_loosens(self):
        # Short Entry: 100.0, Stop: 110.0 (Risk = 10.0). Target: 60.0.
        # Candle 1: Low 81.0 (1.9R profit >= 1.8R). Close 82.0, ATR = 2.0.
        # Trailing stop with mult 1.5: 82.0 + 1.5 * 2.0 = 85.0.
        # Candle 2: Low 80.0, Close 87.0, ATR = 3.0.
        # Raw trail: 87.0 + 4.5 = 91.5.
        # Stop MUST NEVER LOOSEN: cur_stop must stay at 85.0 (cannot rise to 91.5).
        candles = pd.DataFrame([
            {"ts": 1000, "open": 100.0, "high": 101.0, "low": 81.0, "close": 82.0, "volume": 100.0, "atr": 2.0},
            {"ts": 2000, "open": 82.0, "high": 86.0, "low": 80.0, "close": 85.5, "volume": 100.0, "atr": 3.0},
        ])
        cfg_trail = pt.replace(self.cfg_base, exit_be_r=1.2, exit_trail_r=1.8, exit_trail_atr_mult=1.5)
        res = pt.simulate_exit("SHORT", 100.0, 110.0, 60.0, 1.0, 0.10, 10.0, candles, cfg_trail)
        
        self.assertIsNotNone(res)
        self.assertEqual(res["exit_reason"], "STOP")
        self.assertAlmostEqual(res["cur_stop"], 85.0, places=4)

    def test_cur_stop_persists_in_database_and_does_not_confuse_initial_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "paper.db")
            con = pt.connect(db_path)
            
            sig = pt.Signal("pullback", "ETH/USDT", 1000, 2000.0, 1900.0, 2200.0, "test", "LONG")
            opened = pt.open_position(con, self.cfg_base, sig, 2000.0)
            trade_id = opened["id"]
            
            # Initial stop and cur_stop must both be 1900.0
            self.assertEqual(float(opened["stop"]), 1900.0)
            self.assertEqual(float(opened["cur_stop"]), 1900.0)

            # Update cur_stop to 2005.0 (ratcheted to breakeven)
            con.execute("UPDATE trades SET cur_stop=2005.0 WHERE id=?", (trade_id,))
            con.commit()
            con.close()

            # Re-open database (simulating bot restart)
            reopened = pt.connect(db_path)
            row = reopened.execute("SELECT stop, cur_stop FROM trades WHERE id=?", (trade_id,)).fetchone()
            
            # Verify initial stop is preserved AND cur_stop is updated
            self.assertEqual(float(row["stop"]), 1900.0)
            self.assertEqual(float(row["cur_stop"]), 2005.0)
            reopened.close()

    def test_trend_strategy_preserves_ll20_trailing(self):
        # Trend strategy trails at ll20 even if profit < 1.2R
        candles = pd.DataFrame([
            {"ts": 1000, "open": 100.0, "high": 105.0, "low": 98.0, "close": 104.0, "volume": 100.0, "ll20": 101.5},
            {"ts": 2000, "open": 104.0, "high": 106.0, "low": 101.0, "close": 102.0, "volume": 100.0, "ll20": 102.0},
        ])
        res = pt.simulate_exit("LONG", 100.0, 90.0, 140.0, 1.0, 0.10, 10.0, candles, self.cfg_base, strategy="trend")
        self.assertIsNotNone(res)
        self.assertEqual(res["exit_reason"], "STOP")
        self.assertAlmostEqual(res["cur_stop"], 101.5, places=4)


    def test_find_exit_directional_cur_stop_replay(self):
        # Verify that find_exit enforces directional bounding on cur_stop
        # 1. LONG: if db has looser cur_stop (e.g. 85.0 when stop is 90.0), cur_stop is bounded to max(stop, cur_stop) = 90.0
        # If db has tightened cur_stop (e.g. 101.0), it uses 101.0
        trade_long = {
            "id": 1, "strategy": "pullback", "symbol": "ETH/USDT", "side": "LONG",
            "signal_ts": 0, "entry_price": 100.0, "stop": 90.0, "cur_stop": 85.0,
            "target": 120.0, "qty": 1.0, "entry_fee": 0.1, "risk_amt": 10.0
        }
        candles = pd.DataFrame([
            {"ts": 3600000, "open": 100.0, "high": 105.0, "low": 95.0, "close": 102.0, "volume": 10.0, "atr": 2.0}
        ])
        stop_state = {}
        res = pt.find_exit(trade_long, candles, self.cfg_base, stop_state=stop_state)
        self.assertIsNone(res) # trade remains open
        self.assertEqual(stop_state.get("cur_stop"), 90.0) # bounded to max(90.0, 85.0)

        # 2. SHORT: if db has looser cur_stop (e.g. 115.0 when stop is 110.0), cur_stop is bounded to min(110.0, 115.0) = 110.0
        trade_short = {
            "id": 2, "strategy": "short_pullback", "symbol": "ETH/USDT", "side": "SHORT",
            "signal_ts": 0, "entry_price": 100.0, "stop": 110.0, "cur_stop": 115.0,
            "target": 80.0, "qty": 1.0, "entry_fee": 0.1, "risk_amt": 10.0
        }
        stop_state = {}
        res = pt.find_exit(trade_short, candles, self.cfg_base, stop_state=stop_state)
        self.assertIsNone(res)
        self.assertEqual(stop_state.get("cur_stop"), 110.0) # bounded to min(110.0, 115.0)


if __name__ == "__main__":
    unittest.main()
