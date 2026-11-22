import unittest
from types import SimpleNamespace
import pandas as pd
import numpy as np
import paper_trader as pt

class Phase2C4HConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.cfg_enabled = pt.Config(
            timeframe="1h",
            pullback_4h_confirm=True,
            pullback_4h_mode="regime"
        )
        self.cfg_disabled = pt.Config(
            timeframe="1h",
            pullback_4h_confirm=False,
        )

    def _make_4h_series(self, count=220, close_base=100.0, trend="bullish", last_ts=1700000000000):
        tf_4h = pt.TF_MS["4h"]
        rows = []
        cur_ts = last_ts - count * tf_4h
        for i in range(count):
            if trend == "bullish":
                px = close_base + i * 0.5
            elif trend == "bearish":
                px = close_base - i * 0.5
            else:
                px = close_base + (1.0 if i % 2 == 0 else -1.0)
            rows.append({
                "ts": cur_ts, "open": px, "high": px + 1.0, "low": px - 1.0, "close": px, "volume": 100.0
            })
            cur_ts += tf_4h
        df = pd.DataFrame(rows)
        df["ema50"] = pt.ema(df["close"], 50)
        df["ema200"] = pt.ema(df["close"], 200)
        return df

    def test_long_pullback_confirmed_in_bullish_4h(self):
        df_4h = self._make_4h_series(count=220, close_base=100.0, trend="bullish")
        as_of_ts = int(df_4h["ts"].iloc[-1]) + pt.TF_MS["4h"] + 1000
        ok, reason = pt.eval_4h_pullback_confirmation(df_4h, "LONG", as_of_ts, mode="regime")
        self.assertTrue(ok)
        self.assertIn("4H Bullish", reason)

    def test_long_pullback_blocked_in_bearish_4h(self):
        df_4h = self._make_4h_series(count=220, close_base=200.0, trend="bearish")
        as_of_ts = int(df_4h["ts"].iloc[-1]) + pt.TF_MS["4h"] + 1000
        ok, reason = pt.eval_4h_pullback_confirmation(df_4h, "LONG", as_of_ts, mode="regime")
        self.assertFalse(ok)
        self.assertIn("4H not bullish", reason)

    def test_short_pullback_confirmed_in_bearish_4h(self):
        df_4h = self._make_4h_series(count=220, close_base=200.0, trend="bearish")
        as_of_ts = int(df_4h["ts"].iloc[-1]) + pt.TF_MS["4h"] + 1000
        ok, reason = pt.eval_4h_pullback_confirmation(df_4h, "SHORT", as_of_ts, mode="regime")
        self.assertTrue(ok)
        self.assertIn("4H Bearish", reason)

    def test_short_pullback_blocked_in_bullish_4h(self):
        df_4h = self._make_4h_series(count=220, close_base=100.0, trend="bullish")
        as_of_ts = int(df_4h["ts"].iloc[-1]) + pt.TF_MS["4h"] + 1000
        ok, reason = pt.eval_4h_pullback_confirmation(df_4h, "SHORT", as_of_ts, mode="regime")
        self.assertFalse(ok)
        self.assertIn("4H not bearish", reason)

    def test_insufficient_or_missing_4h_data_fails_closed(self):
        # None data
        ok, reason = pt.eval_4h_pullback_confirmation(None, "LONG", 1000000)
        self.assertFalse(ok)
        self.assertIn("Insufficient 4H candle history", reason)

        # Less than 210 candles
        df_short = self._make_4h_series(count=50, trend="bullish")
        as_of_ts = int(df_short["ts"].iloc[-1]) + pt.TF_MS["4h"] + 1000
        ok, reason = pt.eval_4h_pullback_confirmation(df_short, "LONG", as_of_ts)
        self.assertFalse(ok)

    def test_stale_completed_4h_candle_fails_closed(self):
        df_4h = self._make_4h_series(count=220, trend="bullish")
        last_close_ts = int(df_4h["ts"].iloc[-1]) + pt.TF_MS["4h"]
        # as_of_ts is 24 hours after last completed 4H candle (stale)
        as_of_ts = last_close_ts + 24 * 3600 * 1000
        ok, reason = pt.eval_4h_pullback_confirmation(
            df_4h, "LONG", as_of_ts, max_staleness_ms=8 * 3600 * 1000
        )
        self.assertFalse(ok)
        self.assertIn("stale", reason)

    def test_strictly_uses_completed_4h_candles_only(self):
        df_4h = self._make_4h_series(count=220, trend="bullish")
        tf_4h = pt.TF_MS["4h"]
        # Add a forming 4H candle where close has spiked down
        forming_ts = int(df_4h["ts"].iloc[-1]) + tf_4h
        df_with_forming = pd.concat([df_4h, pd.DataFrame([{
            "ts": forming_ts, "open": 50.0, "high": 50.0, "low": 10.0, "close": 10.0, "volume": 1000.0,
            "ema50": 30.0, "ema200": 80.0
        }])], ignore_index=True)
        
        # as_of_ts is halfway through the forming candle
        as_of_ts = forming_ts + tf_4h // 2
        # Should evaluate only the completed candle (which was bullish), ignoring the forming candle
        ok, reason = pt.eval_4h_pullback_confirmation(df_with_forming, "LONG", as_of_ts)
        self.assertTrue(ok)

    def test_filter_disabled_bypasses_all_checks(self):
        sig = pt.Signal("pullback", "ETH/USDT", 1000, 100.0, 95.0, 110.0, "reason", "LONG")
        ok, reason = pt.is_signal_allowed_by_4h_confirmation(self.cfg_disabled, sig, None, 1000)
        self.assertTrue(ok)
        self.assertEqual(reason, "4H confirmation disabled")


if __name__ == "__main__":
    unittest.main()
