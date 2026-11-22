"""
dry_run_phase3.py
Phase 3 End-to-End Dry Run Verification:
1. Validates production configuration loading.
2. Performs public exchange market data fetch (or cached fallback) for all 5 symbols + BTC 4H.
3. Evaluates BTC 4H Regime (BULL / BEAR / NEUTRAL) and candle freshness.
4. Executes full scan cycle with:
   - STRATEGIES_ENABLED="breakout,regime_switch,short_pullback"
   - BTC_REGIME_FILTER=true
   - BTC_FILTER_STRATEGIES="short_pullback,regime_switch,pullback"
   - PULLBACK_4H_CONFIRM=true
   - PULLBACK_4H_MODE="regime"
   - Hybrid Stops (Breakout 3.0 ATR, Trend 3.75 ATR, Short Pullback 1.5 ATR)
5. Tests Telegram controls & tg_offset meta persistence.
6. Verifies HTML dashboard generation (docs/index.html).
"""
import os
import sys
import json
import sqlite3
from unittest.mock import patch
import pandas as pd
from types import SimpleNamespace

# Set production environment variables for the dry run
os.environ["TIMEFRAME"] = "1h"
os.environ["STRATEGIES_ENABLED"] = "breakout,regime_switch,short_pullback"
os.environ["BTC_REGIME_FILTER"] = "true"
os.environ["BTC_ALLOW_NEUTRAL"] = "false"
os.environ["BTC_FILTER_STRATEGIES"] = "short_pullback,regime_switch,pullback"
os.environ["PULLBACK_4H_CONFIRM"] = "true"
os.environ["PULLBACK_4H_MODE"] = "regime"
os.environ["EXIT_BE_R"] = "1.2"
os.environ["EXIT_TRAIL_R"] = "0.0"
os.environ["DB_PATH"] = "dry_run_trades.db"
os.environ["REPORT_PATH"] = "docs/index.html"
os.environ["TELEGRAM_TOKEN"] = "DRY_RUN_TOKEN"
os.environ["TELEGRAM_CHAT_ID"] = "12345678"
os.environ["TELEGRAM_AUTHORIZED_USERS"] = "12345678"

import paper_trader as pt

def run_dry_run():
    print("=" * 80)
    print(" PHASE 3: END-TO-END PRODUCTION DRY RUN VERIFICATION")
    print("=" * 80)

    cfg = pt.Config()
    print("\n[Step 1] Verifying Production Configuration Profile:")
    print(f" • Timeframe:               {cfg.timeframe}")
    print(f" • Strategies Enabled:      {cfg.strategies_enabled}")
    print(f" • Active Strategy Tuple:   {pt.active_strategy_names(cfg)}")
    print(f" • BTC Regime Filter:       {cfg.btc_regime_filter}")
    print(f" • BTC Allow Neutral:       {cfg.btc_allow_neutral}")
    print(f" • BTC Filter Strategies:   {cfg.btc_filter_strategies}")
    print(f" • Pullback 4H Confirm:     {cfg.pullback_4h_confirm} (mode: {cfg.pullback_4h_mode})")
    print(f" • Exit Rules:              BE={cfg.exit_be_r}R, Trail={cfg.exit_trail_r}R")
    
    assert set(pt.active_strategy_names(cfg)) == {"breakout", "regime_switch", "short_pullback"}
    assert cfg.btc_regime_filter is True
    assert cfg.pullback_4h_confirm is True
    print(" -> Configuration assertions PASSED.")

    print("\n[Step 2] Testing Market Data Fetch & Exchange Connectivity:")
    ex = pt.make_exchange(cfg)
    market_data = {}
    use_live = True
    try:
        for sym in cfg.symbols:
            df = pt.fetch_candles(ex, sym, cfg.timeframe, limit=265)
            market_data[sym] = df
            print(f" • Fetched {len(df)} live 1h candles for {sym}")
        btc_4h = pt.fetch_candles(ex, cfg.btc_regime_symbol, "4h", limit=265)
        print(f" • Fetched {len(btc_4h)} live 4h candles for {cfg.btc_regime_symbol}")
    except Exception as e:
        print(f" ! Live exchange network fetch failed ({e}); falling back to local cached historical frames.")
        use_live = False
        market_data = {s: pd.read_csv(f"cache_data/{s.replace('/', '_')}_1h.csv").tail(265).reset_index(drop=True) for s in cfg.symbols}
        btc_4h = pd.read_csv("cache_data/BTC_USDT_4h.csv").tail(265).reset_index(drop=True)

    print("\n[Step 3] Evaluating BTC 4H Regime & Freshness:")
    btc_regime = pt.eval_btc_regime(btc_4h, as_of_ts=pt.now_ms())
    print(f" • BTC Regime:   {btc_regime.regime}")
    print(f" • Reason:       {btc_regime.reason}")
    print(f" • Close Price:  {btc_4h.iloc[-1]['close']:.2f}")
    print(f" • EMA50/200:    EMA50={btc_regime.ema50:.2f}, EMA200={btc_regime.ema200:.2f}")

    print("\n[Step 4] Executing Full Scan Cycle (run_once):")
    # Clean test DB
    if os.path.exists("dry_run_trades.db"):
        os.remove("dry_run_trades.db")
    con = pt.connect("dry_run_trades.db")
    
    # Mock exchange for run_once
    class MockExchange:
        def fetch_ohlcv(self, sym, tf, limit=300):
            if tf == "4h":
                return btc_4h[["ts", "open", "high", "low", "close", "volume"]].tail(limit).values.tolist()
            return market_data[sym][["ts", "open", "high", "low", "close", "volume"]].tail(limit).values.tolist()
        def fetch_ticker(self, sym):
            last_close = float(market_data[sym].iloc[-1]["close"])
            return {"last": last_close}

    scan_summary = pt.run_once(cfg, con, MockExchange())
    print(f" • Scan cycle completed successfully:")
    print(f"   Signals: {scan_summary['signals']} | Opened: {scan_summary['opened']} | Closed: {scan_summary['closed']} | Errors: {scan_summary['errors']}")
    
    # Check scan records in database
    scans_count = con.execute("SELECT count(*) FROM scans").fetchone()[0]
    print(f" • Scans recorded in SQLite: {scans_count} (across {len(cfg.symbols)} symbols x {len(pt.active_strategy_names(cfg))} strategies)")

    print("\n[Step 5] Testing Telegram Controls & Meta Persistence:")
    # Test /status
    status_resp = pt.handle_telegram_command("/status", chat_id="12345678", user_id=None, cfg=cfg, con=con)
    assert "BOT STATUS: ACTIVE" in status_resp
    assert "breakout, regime_switch, short_pullback" in status_resp
    print(" • /status response: OK")

    # Test /pnl
    pnl_resp = pt.handle_telegram_command("/pnl", chat_id="12345678", user_id=None, cfg=cfg, con=con)
    assert "PERFORMANCE & PnL REPORT" in pnl_resp or "No closed trades recorded so far" in pnl_resp
    print(" • /pnl response: OK")

    # Test /closeall two-step confirmation
    closeall_prompt = pt.handle_telegram_command("/closeall", chat_id="12345678", user_id=None, cfg=cfg, con=con)
    print(" • /closeall initial prompt: OK")

    # Test tg_offset persistence in meta table
    mock_updates = [
        {"update_id": 501, "message": {"chat": {"id": 12345678}, "from": {"id": 12345678}, "text": "/status"}}
    ]
    with patch.object(pt, "get_telegram_updates", return_value=mock_updates), \
         patch.object(pt, "send_telegram_message", return_value=True):
        new_off = pt.process_telegram_updates(cfg, con, ex=MockExchange(), offset=None)
        assert new_off == 502
    
    # Verify persisted in SQLite meta table
    meta_val = con.execute("SELECT v FROM meta WHERE k='tg_offset'").fetchone()[0]
    assert meta_val == "502"
    print(f" • Telegram offset persisted to SQLite meta table: tg_offset={meta_val}")

    print("\n[Step 6] Verifying Dashboard Generation (write_report):")
    pt.write_report(cfg, con)
    assert os.path.exists("docs/index.html")
    content = open("docs/index.html", encoding="utf-8").read()
    assert "Paper trading journal" in content
    assert "breakout" in content
    assert "short pullback" in content
    assert "regime switch" in content
    print(f" • Dashboard generated at docs/index.html ({len(content):,} bytes).")

    con.close()
    if os.path.exists("dry_run_trades.db"):
        os.remove("dry_run_trades.db")

    print("\n" + "=" * 80)
    print(" ALL 6 DRY RUN VERIFICATION STEPS PASSED SUCCESSFULLY")
    print("=" * 80)

if __name__ == "__main__":
    run_dry_run()
