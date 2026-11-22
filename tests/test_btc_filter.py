import unittest
import unittest.mock
from types import SimpleNamespace
import pandas as pd
import numpy as np

import paper_trader as pt


def _generate_synthetic_candles(n_candles: int, base_price: float, trend: str = "flat", tf_str: str = "4h") -> pd.DataFrame:
    tf = pt.TF_MS[tf_str]
    ts_start = 1_000_000_000_000
    rows = []
    price = base_price
    for i in range(n_candles):
        if trend == "up":
            price += 1.0
        elif trend == "down":
            price -= 1.0
        t = ts_start + i * tf
        rows.append({
            "ts": t,
            "open": price,
            "high": price + 2.0,
            "low": price - 2.0,
            "close": price,
            "volume": 1000.0,
        })
    return pd.DataFrame(rows)


class BtcRegimeFilterTests(unittest.TestCase):
    def setUp(self):
        self.cfg = pt.Config(
            timeframe="4h",
            btc_regime_filter=True,
            btc_allow_neutral=False,
            btc_regime_symbol="BTC/USDT",
        )

    def test_bullish_regime_detection(self):
        # Generate 250 uptrending 4H candles (Close > EMA50 > EMA200)
        df = _generate_synthetic_candles(250, base_price=100.0, trend="up")
        tf_4h = pt.TF_MS["4h"]
        latest_close_ts = int(df["ts"].iloc[-1]) + tf_4h
        
        info = pt.eval_btc_regime(df, as_of_ts=latest_close_ts)
        self.assertTrue(info.is_valid)
        self.assertEqual(info.regime, "BULLISH")
        self.assertGreater(info.close, info.ema50)
        self.assertGreater(info.ema50, info.ema200)

    def test_bearish_regime_detection(self):
        # Generate 250 downtrending 4H candles (Close < EMA50 < EMA200)
        df = _generate_synthetic_candles(250, base_price=1000.0, trend="down")
        tf_4h = pt.TF_MS["4h"]
        latest_close_ts = int(df["ts"].iloc[-1]) + tf_4h
        
        info = pt.eval_btc_regime(df, as_of_ts=latest_close_ts)
        self.assertTrue(info.is_valid)
        self.assertEqual(info.regime, "BEARISH")
        self.assertLess(info.close, info.ema50)
        self.assertLess(info.ema50, info.ema200)

    def test_neutral_regime_detection(self):
        # Generate 210 uptrending candles then 40 sudden flat/drop candles
        # producing compression where close < ema50 but ema50 > ema200
        df_up = _generate_synthetic_candles(220, base_price=100.0, trend="up")
        # add 30 candles at a price below the recent peak
        last_ts = df_up["ts"].iloc[-1]
        tf_4h = pt.TF_MS["4h"]
        drop_rows = []
        for i in range(1, 31):
            drop_rows.append({
                "ts": last_ts + i * tf_4h,
                "open": 250.0, "high": 252.0, "low": 248.0, "close": 250.0, "volume": 1000.0
            })
        df = pd.concat([df_up, pd.DataFrame(drop_rows)]).reset_index(drop=True)
        latest_close_ts = int(df["ts"].iloc[-1]) + tf_4h
        
        info = pt.eval_btc_regime(df, as_of_ts=latest_close_ts)
        self.assertTrue(info.is_valid)
        self.assertEqual(info.regime, "NEUTRAL")

    def test_btc_self_exemption(self):
        # BTC signal must be allowed even if regime is BEARISH or NEUTRAL
        bearish_info = pt.BtcRegimeInfo("BEARISH", 1000, 50000.0, 51000.0, 52000.0, "Bearish", True)
        btc_long = pt.Signal("pullback", "BTC/USDT", 1000, 50000.0, 48000.0, 55000.0, "reason", "LONG")
        
        allowed, reason = pt.is_signal_allowed_by_btc_filter(self.cfg, btc_long, bearish_info)
        self.assertTrue(allowed)
        self.assertIn("BTC self-exemption", reason)

    def test_long_and_short_filtering_on_altcoins(self):
        bull_info = pt.BtcRegimeInfo("BULLISH", 1000, 60000.0, 58000.0, 55000.0, "Bullish", True)
        bear_info = pt.BtcRegimeInfo("BEARISH", 1000, 50000.0, 52000.0, 55000.0, "Bearish", True)
        neutral_info = pt.BtcRegimeInfo("NEUTRAL", 1000, 55000.0, 55000.0, 55000.0, "Neutral", True)

        alt_long = pt.Signal("pullback", "ETH/USDT", 1000, 3000.0, 2900.0, 3300.0, "reason", "LONG")
        alt_short = pt.Signal("short_pullback", "ETH/USDT", 1000, 3000.0, 3100.0, 2800.0, "reason", "SHORT")

        # In Bullish regime: LONG allowed, SHORT blocked
        ok_l, _ = pt.is_signal_allowed_by_btc_filter(self.cfg, alt_long, bull_info)
        ok_s, reason_s = pt.is_signal_allowed_by_btc_filter(self.cfg, alt_short, bull_info)
        self.assertTrue(ok_l)
        self.assertFalse(ok_s)
        self.assertIn("blocked", reason_s.lower())

        # In Bearish regime: SHORT allowed, LONG blocked
        ok_l2, reason_l2 = pt.is_signal_allowed_by_btc_filter(self.cfg, alt_long, bear_info)
        ok_s2, _ = pt.is_signal_allowed_by_btc_filter(self.cfg, alt_short, bear_info)
        self.assertFalse(ok_l2)
        self.assertTrue(ok_s2)
        self.assertIn("blocked", reason_l2.lower())

        # In Neutral regime with btc_allow_neutral=False: both blocked
        ok_l3, _ = pt.is_signal_allowed_by_btc_filter(self.cfg, alt_long, neutral_info)
        ok_s3, _ = pt.is_signal_allowed_by_btc_filter(self.cfg, alt_short, neutral_info)
        self.assertFalse(ok_l3)
        self.assertFalse(ok_s3)

        # In Neutral regime with btc_allow_neutral=True: both allowed
        cfg_neutral = pt.replace(self.cfg, btc_allow_neutral=True)
        ok_l4, _ = pt.is_signal_allowed_by_btc_filter(cfg_neutral, alt_long, neutral_info)
        ok_s4, _ = pt.is_signal_allowed_by_btc_filter(cfg_neutral, alt_short, neutral_info)
        self.assertTrue(ok_l4)
        self.assertTrue(ok_s4)

    def test_missing_insufficient_and_stale_data_fails_closed(self):
        alt_long = pt.Signal("pullback", "ETH/USDT", 1000, 3000.0, 2900.0, 3300.0, "reason", "LONG")

        # 1. None / Missing
        info_none = pt.eval_btc_regime(None)
        self.assertFalse(info_none.is_valid)
        self.assertEqual(info_none.regime, "MISSING")
        ok, r = pt.is_signal_allowed_by_btc_filter(self.cfg, alt_long, info_none)
        self.assertFalse(ok)

        # 2. Insufficient candles (< 210)
        df_short = _generate_synthetic_candles(150, base_price=100.0, trend="up")
        tf_4h = pt.TF_MS["4h"]
        info_short = pt.eval_btc_regime(df_short, as_of_ts=int(df_short["ts"].iloc[-1]) + tf_4h)
        self.assertFalse(info_short.is_valid)
        self.assertEqual(info_short.regime, "INSUFFICIENT")
        ok, _ = pt.is_signal_allowed_by_btc_filter(self.cfg, alt_long, info_short)
        self.assertFalse(ok)

        # 3. Stale data (last completed candle is > 8 hours old)
        df_full = _generate_synthetic_candles(250, base_price=100.0, trend="up")
        last_close_ts = int(df_full["ts"].iloc[-1]) + tf_4h
        stale_as_of = last_close_ts + 10 * 3600 * 1000 # 10 hours later
        info_stale = pt.eval_btc_regime(df_full, as_of_ts=stale_as_of)
        self.assertFalse(info_stale.is_valid)
        self.assertEqual(info_stale.regime, "STALE")
        ok, r_stale = pt.is_signal_allowed_by_btc_filter(self.cfg, alt_long, info_stale)
        self.assertFalse(ok)
        self.assertIn("stale", r_stale.lower())

    def test_only_completed_candles_used(self):
        # A candle at ts T closes at T + 4h. If as_of_ts is T + 2h, candle T is NOT completed!
        df = _generate_synthetic_candles(250, base_price=100.0, trend="up")
        tf_4h = pt.TF_MS["4h"]
        last_candle_ts = int(df["ts"].iloc[-1])
        # Probe at midpoint of forming candle
        forming_as_of = last_candle_ts + 2 * 3600 * 1000
        
        info = pt.eval_btc_regime(df, as_of_ts=forming_as_of)
        # The last completed candle must be candle 248 (not candle 249)
        expected_completed_ts = int(df["ts"].iloc[-2])
        self.assertEqual(info.ts, expected_completed_ts)

    def test_disabling_filter_preserves_existing_behavior(self):
        cfg_off = pt.replace(self.cfg, btc_regime_filter=False)
        bear_info = pt.BtcRegimeInfo("BEARISH", 1000, 50000.0, 52000.0, 55000.0, "Bearish", True)
        alt_long = pt.Signal("pullback", "ETH/USDT", 1000, 3000.0, 2900.0, 3300.0, "reason", "LONG")

        # When filter is off, altcoin long is allowed even if BTC is bearish
        allowed, reason = pt.is_signal_allowed_by_btc_filter(cfg_off, alt_long, bear_info)
        self.assertTrue(allowed)
        self.assertIn("disabled", reason.lower())

    def test_existing_position_management_continues_when_btc_unavailable(self):
        # In a simulated live cycle with open trade on ETH, even if BTC data fails,
        # open position exit checks still execute
        con = pt.connect(":memory:")
        tf = pt.TF_MS["4h"]
        
        # Mock exchange that fails for BTC/USDT but succeeds for ETH/USDT
        raw_eth = _generate_synthetic_candles(265, base_price=2000.0, trend="up")
        # Hit target on ETH on the very next candle
        raw_eth.iloc[-1, raw_eth.columns.get_loc("high")] = 2300.0
        signal_ts = int(raw_eth.iloc[-2]["ts"])
        latest_ts = int(raw_eth["ts"].iloc[-1])

        # Insert an open trade entered at candle -2
        con.execute(
            """INSERT INTO trades (strategy, symbol, timeframe, signal_ts, entry_ts, entry_price,
                                  stop, target, qty, notional, risk_amt, entry_fee, reason, side, status)
               VALUES ('pullback', 'ETH/USDT', '4h', ?, ? + ?, 2000.0, 1900.0, 2200.0, 1.0, 2000.0, 100.0, 2.0, 'test', 'LONG', 'OPEN')""",
            (signal_ts, signal_ts, tf)
        )
        con.commit()

        class FailingBtcExchange:
            def fetch_ohlcv(self, symbol, timeframe, limit=300):
                if symbol == "BTC/USDT":
                    raise RuntimeError("Simulated network outage on BTC")
                return raw_eth.values.tolist()

        cfg_active = pt.replace(self.cfg, symbols=("BTC/USDT", "ETH/USDT"), timeframe="4h")
        
        # Run cycle with mocked current time and mocked sleep
        with unittest.mock.patch("paper_trader.now_ms", return_value=latest_ts + tf + 1000), \
             unittest.mock.patch("time.sleep"):
            summary = pt.run_once(cfg_active, con, FailingBtcExchange())

        # Verify exit succeeded despite BTC failure
        self.assertEqual(summary["closed"], 1)
        trade = con.execute("SELECT status, exit_reason FROM trades WHERE symbol='ETH/USDT'").fetchone()
        self.assertEqual(trade["status"], "CLOSED")
        self.assertEqual(trade["exit_reason"], "TARGET")

    def test_live_cycle_scanner_blocks_altcoin_in_adverse_btc_regime(self):
        # When BTC 4H is BEARISH, altcoin LONG signal is skipped by scanner in run_once
        tf = pt.TF_MS["4h"]
        ts = [i * tf for i in range(266)]
        
        # Downtrending BTC (BEARISH)
        btc_raw = pd.DataFrame([{
            "ts": t, "open": 50000.0 - i * 10, "high": 50010.0 - i * 10,
            "low": 49990.0 - i * 10, "close": 50000.0 - i * 10, "volume": 1000.0
        } for i, t in enumerate(ts)])
        
        # Flat ETH with a next candle open available
        eth_raw = pd.DataFrame([{
            "ts": t, "open": 2000.0, "high": 2010.0, "low": 1990.0,
            "close": 2000.0, "volume": 500.0
        } for i, t in enumerate(ts)])

        def candidate_eth_long(symbol, last, prev, n):
            signal = pt.Signal("pullback", symbol, int(last.ts), 2000.0, 1900.0, 2200.0, "eth breakout", "LONG")
            return SimpleNamespace(signal=signal, passed=True, checks=[("Base check", True, "ok")])

        def fake_fetch_candles(ex, symbol, timeframe, limit=300):
            return btc_raw if symbol == "BTC/USDT" else eth_raw

        con = pt.connect(":memory:")
        cfg_active = pt.replace(self.cfg, symbols=("BTC/USDT", "ETH/USDT"), timeframe="4h", strategies_enabled="pullback")
        try:
            with unittest.mock.patch.object(pt, "fetch_candles", side_effect=fake_fetch_candles), \
                 unittest.mock.patch.object(pt, "now_ms", return_value=ts[264] + tf + 1000), \
                 unittest.mock.patch.dict(pt.STRATEGIES, {"pullback": candidate_eth_long}, clear=True):
                summary = pt.run_once(cfg_active, con, SimpleNamespace())

            # Opened trades should be 0 because altcoin LONG was blocked
            self.assertEqual(summary["opened"], 0)
            trade_count = con.execute("SELECT count(*) FROM trades").fetchone()[0]
            self.assertEqual(trade_count, 0)

            # Scans table should record SKIPPED with BTC filter reason in checks
            scan_row = con.execute("SELECT status, checks FROM scans WHERE symbol='ETH/USDT' AND strategy='pullback'").fetchone()
            self.assertIsNotNone(scan_row)
            self.assertEqual(scan_row["status"], "SKIPPED")
            self.assertIn("BTC 4H regime filter", scan_row["checks"])
            self.assertIn("BEARISH", scan_row["checks"])

            # Skip event logged for altcoin
            skip_event = con.execute("SELECT text FROM events WHERE kind='skip' AND text LIKE '%ETH/USDT%'").fetchone()
            self.assertIsNotNone(skip_event)
            self.assertIn("blocked by BTC 4H filter", skip_event["text"])
        finally:
            con.close()

    def test_production_path_1h_scanner_cycle_blocks_altcoin_and_manages_open_trade(self):
        # Production path: timeframe="1h".
        # Verifies:
        # 1. BTC 4H regime is fetched and evaluated exactly once per scan cycle.
        # 2. Existing open trade position management (exits) executes normally.
        # 3. Adverse BTC 4H regime (BEARISH) blocks candidate altcoin LONG signal.
        con = pt.connect(":memory:")
        tf_1h = pt.TF_MS["1h"]
        tf_4h = pt.TF_MS["4h"]
        
        # 1. Generate 4H candles for BTC (Confirmed BEARISH: Close < EMA50 < EMA200)
        btc_4h = _generate_synthetic_candles(250, base_price=60000.0, trend="down", tf_str="4h")
        last_4h_close_ts = int(btc_4h["ts"].iloc[-1]) + tf_4h
        
        # 2. Generate 1H candles aligned to the same latest timestamp
        # 266 1H candles ending at last_4h_close_ts
        start_1h = last_4h_close_ts - 265 * tf_1h
        ts_1h = [start_1h + i * tf_1h for i in range(266)]

        btc_1h = pd.DataFrame([{
            "ts": t, "open": 50000.0, "high": 50050.0, "low": 49950.0, "close": 50000.0, "volume": 100.0
        } for t in ts_1h])

        # ETH 1H candles: last candle spikes to 2200 to hit existing trade target
        eth_1h = pd.DataFrame([{
            "ts": t, "open": 2000.0, "high": 2010.0 if i < 264 else 2250.0,
            "low": 1990.0, "close": 2000.0, "volume": 100.0
        } for i, t in enumerate(ts_1h)])

        # 3. Insert an existing OPEN trade for ETH/USDT entered at candle 263
        signal_ts = int(ts_1h[263])
        con.execute(
            """INSERT INTO trades (strategy, symbol, timeframe, signal_ts, entry_ts, entry_price,
                                  stop, target, qty, notional, risk_amt, entry_fee, reason, side, status)
               VALUES ('pullback', 'ETH/USDT', '1h', ?, ? + ?, 2000.0, 1900.0, 2200.0, 1.0, 2000.0, 100.0, 2.0, 'init', 'LONG', 'OPEN')""",
            (signal_ts, signal_ts, tf_1h)
        )
        con.commit()

        # Track exchange fetch calls
        fetch_calls = []

        def mock_fetch_candles(ex, symbol, timeframe, limit=300):
            fetch_calls.append((symbol, timeframe))
            if timeframe == "1h":
                return btc_1h if symbol == "BTC/USDT" else eth_1h
            elif timeframe == "4h" and symbol == "BTC/USDT":
                return btc_4h
            raise ValueError(f"Unexpected fetch: {symbol} {timeframe}")

        # Candidate signal for ETH
        def candidate_eth_signal(symbol, last, prev, n):
            sig = None
            if symbol == "ETH/USDT":
                sig = pt.Signal("pullback", symbol, int(last.ts), 2000.0, 1900.0, 2200.0, "test pullback", "LONG")
            return SimpleNamespace(signal=sig, passed=bool(sig), checks=[("Trend check", True, "ok")])

        cfg_1h = pt.Config(
            timeframe="1h",
            symbols=("BTC/USDT", "ETH/USDT"),
            btc_regime_filter=True,
            btc_allow_neutral=False,
            btc_regime_symbol="BTC/USDT",
            strategies_enabled="pullback"
        )

        now_time = int(ts_1h[264]) + tf_1h + 1000

        try:
            with unittest.mock.patch.object(pt, "fetch_candles", side_effect=mock_fetch_candles), \
                 unittest.mock.patch.object(pt, "now_ms", return_value=now_time), \
                 unittest.mock.patch.dict(pt.STRATEGIES, {"pullback": candidate_eth_signal}, clear=True):
                summary = pt.run_once(cfg_1h, con, SimpleNamespace())

            # Verification 1: BTC 4H was fetched exactly once during the 1H cycle
            btc_4h_fetches = [call for call in fetch_calls if call == ("BTC/USDT", "4h")]
            self.assertEqual(len(btc_4h_fetches), 1)

            # Verification 2: Existing position was successfully managed and closed via TARGET
            self.assertEqual(summary["closed"], 1)
            trade = con.execute("SELECT status, exit_reason FROM trades WHERE symbol='ETH/USDT'").fetchone()
            self.assertEqual(trade["status"], "CLOSED")
            self.assertEqual(trade["exit_reason"], "TARGET")

            # Verification 3: New candidate ALTCOIN LONG entry was blocked by BTC 4H BEARISH regime
            self.assertEqual(summary["opened"], 0)
            open_count = con.execute("SELECT count(*) FROM trades WHERE status='OPEN'").fetchone()[0]
            self.assertEqual(open_count, 0)

            # Verification 4: Scan and event logs recorded the block
            scan = con.execute("SELECT status, checks FROM scans WHERE symbol='ETH/USDT' AND strategy='pullback'").fetchone()
            self.assertIsNotNone(scan)
            self.assertEqual(scan["status"], "SKIPPED")
            self.assertIn("BTC 4H regime filter", scan["checks"])
            self.assertIn("BEARISH", scan["checks"])

            skip_event = con.execute("SELECT text FROM events WHERE kind='skip' AND text LIKE '%ETH/USDT%'").fetchone()
            self.assertIsNotNone(skip_event)
            self.assertIn("blocked by BTC 4H filter", skip_event["text"])
        finally:
            con.close()


if __name__ == "__main__":
    unittest.main()

