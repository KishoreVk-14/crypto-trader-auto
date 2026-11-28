#!/usr/bin/env python3
"""
paper_trader.py - backtest AND forward-test (paper trade) crypto strategies; HTML dashboard.

Commands
    python paper_trader.py backtest # replay ~2 years of 4h history with the SAME rules as live
    python paper_trader.py run      # one cycle (use with cron / GitHub Actions)
    python paper_trader.py loop     # run forever, waking after each candle close
    python paper_trader.py report   # rebuild docs/index.html from the journal

Everything is configurable through environment variables (see Config).
Strategies include long, short, and regime-switching setups, risk a fixed % of paper
equity per trade, cap correlated directional exposure, and include exchange fees + slippage.
"""
from __future__ import annotations

import argparse
import html
import json
import logging
import math
import os
import sqlite3
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

log = logging.getLogger("paper_trader")

TF_MS = {
    "1m": 60_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
    "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000, "1d": 86_400_000,
}


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("true", "1", "yes", "y", "t", "on")


@dataclass(frozen=True)
class Config:
    exchange: str = os.getenv("EXCHANGE", "okx")
    symbols: tuple = tuple(
        s.strip()
        for s in os.getenv("SYMBOLS", "BTC/USDT,ETH/USDT,SOL/USDT,XRP/USDT,ADA/USDT").split(",")
        if s.strip()
    )
    timeframe: str = os.getenv("TIMEFRAME", "4h")             # 4h default to beat fee drag
    candles: int = _env_int("CANDLES", 300)                   # history fetched per symbol
    start_equity: float = _env_float("START_EQUITY", 1000.0)  # per strategy, in quote currency
    risk_pct: float = _env_float("RISK_PCT", 0.01)            # equity risked per trade
    max_pos_pct: float = _env_float("MAX_POS_PCT", 0.20)      # max notional per position
    max_same_side: int = _env_int("MAX_SAME_SIDE", 2)         # max concurrent LONG or SHORT per strategy
    strategies_enabled: str = os.getenv("STRATEGIES_ENABLED", "breakout,trend,regime_switch,short_pullback")  # comma-separated names
    fee: float = _env_float("FEE", 0.001)                     # per side (0.1%)
    slippage: float = _env_float("SLIPPAGE", 0.0005)          # per side (0.05%)
    max_bars: int = _env_int("MAX_BARS", 48)                  # base time stop
    min_notional: float = _env_float("MIN_NOTIONAL", 10.0)
    db_path: str = os.getenv("DB_PATH", "trades.db")
    report_path: str = os.getenv("REPORT_PATH", "docs/index.html")
    min_trades_ready: int = _env_int("MIN_TRADES_READY", 30)
    backtest_days: int = _env_int("BACKTEST_DAYS", 730)
    backtest_path: str = os.getenv("BACKTEST_PATH", "backtest_4h.json")
    btc_regime_filter: bool = _env_bool("BTC_REGIME_FILTER", False)
    btc_allow_neutral: bool = _env_bool("BTC_ALLOW_NEUTRAL", False)
    btc_regime_symbol: str = os.getenv("BTC_REGIME_SYMBOL", "BTC/USDT")
    btc_filter_strategies: str = os.getenv("BTC_FILTER_STRATEGIES", "all")
    # Exit configuration (Phase 2B)
    exit_be_r: float = _env_float("EXIT_BE_R", 1.2)
    exit_trail_r: float = _env_float("EXIT_TRAIL_R", 0.0)
    exit_trail_atr_mult: float = _env_float("EXIT_TRAIL_ATR_MULT", 1.5)
    # 4H confirmation for 1H pullbacks (Phase 2C)
    pullback_4h_confirm: bool = _env_bool("PULLBACK_4H_CONFIRM", False)
    pullback_4h_mode: str = os.getenv("PULLBACK_4H_MODE", "regime")
    # Telegram interactive controls (Phase 2D)
    telegram_token: str = os.getenv("TELEGRAM_TOKEN", "")
    telegram_chat_id: str = os.getenv("TELEGRAM_CHAT_ID", "")
    telegram_authorized_users: str = os.getenv("TELEGRAM_AUTHORIZED_USERS", "")
    # Phase 4A: AI Trading Desk & Shadow War Room
    ai_desk_enabled: bool = _env_bool("AI_DESK_ENABLED", False)
    ai_desk_mode: str = os.getenv("AI_DESK_MODE", "shadow")
    ai_fail_open: bool = _env_bool("AI_FAIL_OPEN", True)
    gemini_api_key: str = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")
    model_manfred: str = os.getenv("MODEL_MANFRED", "gemini-3.5-flash-lite")
    model_kishore: str = os.getenv("MODEL_KISHORE", "gemini-3.5-flash-lite")
    model_jino: str = os.getenv("MODEL_JINO", "gemini-4-hydrogen")
    model_boss: str = os.getenv("MODEL_BOSS", "gemini-4-hydrogen")
    boss_max_weekly_loss_pct: float = _env_float("BOSS_MAX_WEEKLY_LOSS_PCT", 0.05)
    desk_feed_path: str = os.getenv("DESK_FEED_PATH", "docs/desk_feed.json")
    desk_report_path: str = os.getenv("DESK_REPORT_PATH", "docs/desk.html")


# --------------------------------------------------------------------------- #
# Time helpers (module-level so tests can patch now_ms)
# --------------------------------------------------------------------------- #
def now_ms() -> int:
    return int(time.time() * 1000)


def fmt_ts(ms: int | float | None) -> str:
    if ms is None or (isinstance(ms, float) and math.isnan(ms)):
        return "-"
    return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


# --------------------------------------------------------------------------- #
# Market data
# --------------------------------------------------------------------------- #
def make_exchange(cfg: Config):
    import ccxt  # imported lazily so report/tests work without it

    if not hasattr(ccxt, cfg.exchange):
        raise SystemExit(f"Unknown ccxt exchange '{cfg.exchange}'")
    return getattr(ccxt, cfg.exchange)({"enableRateLimit": True, "timeout": 20_000})


def fetch_candles(ex, symbol: str, timeframe: str, limit: int, retries: int = 3) -> pd.DataFrame:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            raw = ex.fetch_ohlcv(symbol, timeframe, limit=limit)
            df = pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "volume"])
            return df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
        except Exception as e:
            last_err = e
            log.warning("fetch %s attempt %d/%d failed: %s", symbol, attempt, retries, e)
            time.sleep(2 * attempt)
    raise RuntimeError(f"could not fetch {symbol}: {last_err}")


# --------------------------------------------------------------------------- #
# Indicators
# --------------------------------------------------------------------------- #
def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift()
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up = df["high"].diff()
    dn = -df["low"].diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    tr = atr(df, n)
    plus_di = 100 * (plus_dm.ewm(alpha=1 / n, adjust=False).mean() / tr.replace(0, np.nan))
    minus_di = 100 * (minus_dm.ewm(alpha=1 / n, adjust=False).mean() / tr.replace(0, np.nan))
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean().fillna(0.0)


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["ema50"] = ema(d["close"], 50)
    d["ema200"] = ema(d["close"], 200)
    d["ema200_prev5"] = d["ema200"].shift(5)               # 5-bar slope reference
    d["rsi"] = rsi(d["close"], 14)
    d["atr"] = atr(d, 14)
    d["adx"] = adx(d, 14)                                   # trend strength filter
    d["hh20"] = d["high"].rolling(20).max().shift(1)        # prior 20-bar high
    d["vol_ma"] = d["volume"].rolling(20).mean().shift(1)   # prior 20-bar avg volume
    d["hh55"] = d["high"].rolling(55).max().shift(1)        # prior 55-bar high
    d["ll20"] = d["low"].rolling(20).min().shift(1)         # prior 20-bar low
    return d


# --------------------------------------------------------------------------- #
# Strategies (evaluated on the last CLOSED candle; shared by live & backtest)
# --------------------------------------------------------------------------- #
@dataclass
class Signal:
    strategy: str
    symbol: str
    signal_ts: int
    entry: float
    stop: float
    target: float
    reason: str
    side: str = "LONG"


@dataclass
class Scan:
    checks: list                      # [(label, passed, detail), ...]
    signal: Signal | None = None

    @property
    def passed(self) -> int:
        return sum(1 for _, ok, _ in self.checks if ok)


IND_COLS = ["ema50", "ema200", "ema200_prev5", "rsi", "atr", "adx", "hh20", "vol_ma", "hh55", "ll20"]


def _not_ready(last, n: int) -> Scan | None:
    if n < 210 or any(math.isnan(getattr(last, c)) for c in IND_COLS):
        return Scan([("Enough candle history (210+)", False, f"{n} candles")])
    return None


def _finish(name, symbol, last, checks, stop, target, reason, side="LONG") -> Scan:
    sig = None
    if all(ok for _, ok, _ in checks):
        sig = Signal(name, symbol, int(last.ts), float(last.close), float(stop), float(target), reason, side)
    return Scan(checks, sig)


def strat_pullback(symbol, last, prev, n) -> Scan:
    """Uptrend pullback: EMA50 > rising EMA200, ADX >= 18, RSI turns up through 42 on green candle. Stop 1.5 ATR, 2.5R."""
    if (nr := _not_ready(last, n)) is not None:
        return nr
    rising = last.ema200 > last.ema200_prev5
    checks = [
        ("Uptrend: EMA50 > rising EMA200", bool(last.ema50 > last.ema200 and rising),
         f"EMA50 {last.ema50:.6g} vs EMA200 {last.ema200:.6g}"),
        ("Trend strength: ADX >= 18", bool(last.adx >= 18), f"ADX {last.adx:.1f}"),
        ("Price above EMA200", bool(last.close > last.ema200), f"price {last.close:.6g}"),
        ("RSI turned up through 42", bool(prev.rsi < 42 <= last.rsi), f"RSI {prev.rsi:.0f} -> {last.rsi:.0f}"),
        ("Last candle is green", bool(last.close > last.open), "green" if last.close > last.open else "red"),
    ]
    risk = 1.5 * last.atr
    return _finish("pullback", symbol, last, checks, last.close - risk, last.close + 2.5 * risk,
                   f"RSI {prev.rsi:.0f}->{last.rsi:.0f} in rising uptrend")


def strat_breakout(symbol, last, prev, n) -> Scan:
    """Volume breakout: close above prior 20-bar high on 1.5x volume with ADX >= 20 & rising EMA200. Stop 3 ATR, 2.5R."""
    if (nr := _not_ready(last, n)) is not None:
        return nr
    vr = last.volume / last.vol_ma if last.vol_ma else 0.0
    rising = last.ema200 > last.ema200_prev5
    checks = [
        ("Uptrend: EMA50 > rising EMA200", bool(last.ema50 > last.ema200 and rising),
         f"EMA50 {last.ema50:.6g} vs EMA200 {last.ema200:.6g}"),
        ("Trend strength: ADX >= 20", bool(last.adx >= 20), f"ADX {last.adx:.1f}"),
        ("Close above prior 20-candle high", bool(last.close > last.hh20),
         f"close {last.close:.6g} vs high {last.hh20:.6g}"),
        ("Volume at least 1.5x average", bool(vr > 1.5), f"{vr:.1f}x average"),
    ]
    risk = 3.0 * last.atr
    return _finish("breakout", symbol, last, checks, last.close - risk, last.close + 2.5 * risk,
                   f"20-candle breakout, volume {vr:.1f}x")


def strat_trend(symbol, last, prev, n) -> Scan:
    """Donchian trend entry: fresh close above 55-bar high above rising EMA200 & ADX >= 20. Trailed stop (3.75 ATR), 4R ceiling."""
    if (nr := _not_ready(last, n)) is not None:
        return nr
    rising = last.ema200 > last.ema200_prev5
    checks = [
        ("Price above rising EMA200", bool(last.close > last.ema200 and rising),
         f"price {last.close:.6g} vs EMA200 {last.ema200:.6g}"),
        ("Trend strength: ADX >= 20", bool(last.adx >= 20), f"ADX {last.adx:.1f}"),
        ("Close above prior 55-candle high", bool(last.close > last.hh55),
         f"close {last.close:.6g} vs high {last.hh55:.6g}"),
        ("Fresh breakout (previous candle was not one)", bool(prev.close <= prev.hh55),
         "new breakout" if prev.close <= prev.hh55 else "already above the high"),
    ]
    risk = 3.75 * last.atr
    return _finish("trend", symbol, last, checks, last.close - risk, last.close + 4.0 * risk,
                   "55-candle trend breakout (trailed)")


def strat_short_pullback(symbol, last, prev, n) -> Scan:
    """SHORT: downtrend rally. EMA50 < falling EMA200, ADX >= 18, RSI turns down through 58 on red candle. Stop 1.5 ATR, 2.2R."""
    if (nr := _not_ready(last, n)) is not None:
        return nr
    falling = last.ema200 < last.ema200_prev5
    checks = [
        ("Downtrend: EMA50 < falling EMA200", bool(last.ema50 < last.ema200 and falling),
         f"EMA50 {last.ema50:.6g} vs EMA200 {last.ema200:.6g}"),
        ("Trend strength: ADX >= 18", bool(last.adx >= 18), f"ADX {last.adx:.1f}"),
        ("Price below EMA200", bool(last.close < last.ema200), f"price {last.close:.6g}"),
        ("RSI turned down through 58", bool(prev.rsi > 58 >= last.rsi), f"RSI {prev.rsi:.0f} -> {last.rsi:.0f}"),
        ("Last candle is red", bool(last.close < last.open), "red" if last.close < last.open else "green"),
    ]
    risk = 1.5 * last.atr
    return _finish("short_pullback", symbol, last, checks, last.close + risk, last.close - 2.2 * risk,
                   f"RSI {prev.rsi:.0f}->{last.rsi:.0f} in downtrend", "SHORT")


def strat_short_breakdown(symbol, last, prev, n) -> Scan:
    """SHORT: close below prior 20-bar low on 1.5x volume in falling downtrend with ADX >= 20. Stop 2 ATR, 2.2R."""
    if (nr := _not_ready(last, n)) is not None:
        return nr
    vr = last.volume / last.vol_ma if last.vol_ma else 0.0
    falling = last.ema200 < last.ema200_prev5
    checks = [
        ("Downtrend: EMA50 < falling EMA200", bool(last.ema50 < last.ema200 and falling),
         f"EMA50 {last.ema50:.6g} vs EMA200 {last.ema200:.6g}"),
        ("Trend strength: ADX >= 20", bool(last.adx >= 20), f"ADX {last.adx:.1f}"),
        ("Close below prior 20-candle low", bool(last.close < last.ll20),
         f"close {last.close:.6g} vs low {last.ll20:.6g}"),
        ("Volume at least 1.5x average", bool(vr > 1.5), f"{vr:.1f}x average"),
    ]
    risk = 2.0 * last.atr
    return _finish("short_breakdown", symbol, last, checks, last.close + risk, last.close - 2.2 * risk,
                   f"20-candle breakdown, volume {vr:.1f}x", "SHORT")


def strat_regime_switch(symbol, last, prev, n) -> Scan:
    """ADAPTIVE: Trades Breakout in bull regimes (EMA50 >= EMA200) and Short Pullback in bear regimes."""
    if (nr := _not_ready(last, n)) is not None:
        return nr
    if last.ema50 >= last.ema200:
        sc = strat_breakout(symbol, last, prev, n)
    else:
        sc = strat_short_pullback(symbol, last, prev, n)
    if sc.signal is not None:
        sc.signal.strategy = "regime_switch"
    return sc


STRATEGIES = {
    "regime_switch": strat_regime_switch,
    "short_pullback": strat_short_pullback,
    "breakout": strat_breakout,
    "trend": strat_trend,
    "short_breakdown": strat_short_breakdown,
    "pullback": strat_pullback,
}
def active_strategy_names(cfg: Config) -> tuple[str, ...]:
    """Return configured strategies; default to all for backward compatibility."""
    configured = cfg.strategies_enabled.strip().lower()
    if not configured or configured == "all":
        return tuple(STRATEGIES)
    names = tuple(dict.fromkeys(name.strip() for name in configured.split(",") if name.strip()))
    unknown = sorted(set(names) - set(STRATEGIES))
    if unknown:
        raise ValueError(f"Unknown strategy name(s) in STRATEGIES_ENABLED: {', '.join(unknown)}")
    if not names:
        raise ValueError("STRATEGIES_ENABLED must be 'all' or a comma-separated strategy list")
    return names


INFO = {
    "regime_switch": "ADAPTIVE: Long breakouts in bull regime, short rallies in bear regime",
    "short_pullback": "SHORT: sells rallies inside a falling downtrend",
    "breakout": "LONG: buys strong volume breakouts in rising uptrend",
    "trend": "LONG: rides 55-candle breakouts with trailing stop",
    "short_breakdown": "SHORT: sells strong volume breakdowns",
    "pullback": "LONG: buys dips inside a rising uptrend",
}


# --------------------------------------------------------------------------- #
# BTC 4H Regime Filter
# --------------------------------------------------------------------------- #
@dataclass
class BtcRegimeInfo:
    regime: str  # "BULLISH", "BEARISH", "NEUTRAL", "MISSING", "STALE", "INSUFFICIENT"
    ts: int | None
    close: float | None
    ema50: float | None
    ema200: float | None
    reason: str
    is_valid: bool


def resample_to_4h(df_1h: pd.DataFrame) -> pd.DataFrame:
    """Resamples 1h OHLCV candles to 4h OHLCV candles."""
    if df_1h.empty:
        return df_1h
    df = df_1h.copy()
    tf_4h = TF_MS["4h"]
    df["bucket"] = (df["ts"] // tf_4h) * tf_4h
    grouped = df.groupby("bucket")
    res = pd.DataFrame({
        "ts": grouped["bucket"].first(),
        "open": grouped["open"].first(),
        "high": grouped["high"].max(),
        "low": grouped["low"].min(),
        "close": grouped["close"].last(),
        "volume": grouped["volume"].sum(),
    }).reset_index(drop=True)
    return res


def eval_btc_regime(btc_4h_df: pd.DataFrame | None, as_of_ts: int | None = None,
                    max_staleness_ms: int | None = None) -> BtcRegimeInfo:
    """Evaluates the BTC 4H market regime on completed candles only.
    - BULLISH: Close > EMA50 and EMA50 > EMA200
    - BEARISH: Close < EMA50 and EMA50 < EMA200
    - NEUTRAL: Otherwise
    """
    tf_4h = TF_MS["4h"]
    if as_of_ts is None:
        as_of_ts = now_ms()
    if max_staleness_ms is None:
        max_staleness_ms = 2 * tf_4h  # 8 hours

    if btc_4h_df is None or len(btc_4h_df) == 0:
        return BtcRegimeInfo("MISSING", None, None, None, None, "No BTC 4H data available", False)

    # 1. Strictly completed 4H candles only (never currently forming candle)
    completed = btc_4h_df[btc_4h_df["ts"] + tf_4h <= as_of_ts].reset_index(drop=True)

    # 2. Require at least 210 completed candles for valid EMA200 calculation
    if len(completed) < 210:
        return BtcRegimeInfo("INSUFFICIENT", None, None, None, None,
                             f"Insufficient completed BTC 4H candles ({len(completed)} < 210)", False)

    # 3. Check data freshness
    last_candle = completed.iloc[-1]
    last_close_ts = int(last_candle["ts"]) + tf_4h
    age_ms = as_of_ts - last_close_ts
    if age_ms > max_staleness_ms:
        return BtcRegimeInfo("STALE", int(last_candle["ts"]), float(last_candle["close"]), None, None,
                             f"BTC 4H candle is stale ({age_ms / 3600000:.1f}h old > {max_staleness_ms / 3600000:.1f}h limit)", False)

    # 4. Compute indicators on completed candles
    d = completed.copy()
    if "ema50" not in d.columns or d["ema50"].isna().any():
        d["ema50"] = ema(d["close"], 50)
    if "ema200" not in d.columns or d["ema200"].isna().any():
        d["ema200"] = ema(d["close"], 200)

    last = d.iloc[-1]
    close = float(last["close"])
    ema50 = float(last["ema50"])
    ema200 = float(last["ema200"])

    if math.isnan(ema50) or math.isnan(ema200):
        return BtcRegimeInfo("INSUFFICIENT", int(last["ts"]), close, None, None, "EMA calculation returned NaN", False)

    # 5. Classify regime
    if close > ema50 and ema50 > ema200:
        regime = "BULLISH"
        reason = f"BTC 4H Close ({close:.1f}) > EMA50 ({ema50:.1f}) > EMA200 ({ema200:.1f})"
    elif close < ema50 and ema50 < ema200:
        regime = "BEARISH"
        reason = f"BTC 4H Close ({close:.1f}) < EMA50 ({ema50:.1f}) < EMA200 ({ema200:.1f})"
    else:
        regime = "NEUTRAL"
        reason = f"BTC 4H Close={close:.1f}, EMA50={ema50:.1f}, EMA200={ema200:.1f} (mixed/compression)"

    return BtcRegimeInfo(regime, int(last["ts"]), close, ema50, ema200, reason, True)


def is_signal_allowed_by_btc_filter(cfg: Config, sig: Signal, btc_regime: BtcRegimeInfo | None) -> tuple[bool, str]:
    """Applies BTC 4H regime filter to a candidate signal."""
    if not cfg.btc_regime_filter:
        return True, "BTC regime filter disabled"

    # BTC itself is exempt from its own filter
    if sig.symbol == cfg.btc_regime_symbol or sig.symbol.startswith("BTC/"):
        return True, "BTC self-exemption"

    # Missing/invalid/stale BTC data fails closed for altcoins
    if btc_regime is None or not btc_regime.is_valid:
        reason = btc_regime.reason if btc_regime else "No BTC regime info provided"
        return False, f"BTC 4H data invalid or unavailable: {reason}"

    if btc_regime.regime == "BULLISH":
        if sig.side == "LONG":
            return True, "BULLISH BTC regime permits altcoin LONG"
        return False, f"Altcoin SHORT blocked: BTC 4H is BULLISH ({btc_regime.reason})"

    if btc_regime.regime == "BEARISH":
        if sig.side == "SHORT":
            return True, "BEARISH BTC regime permits altcoin SHORT"
        return False, f"Altcoin LONG blocked: BTC 4H is BEARISH ({btc_regime.reason})"

    # NEUTRAL regime
    if cfg.btc_allow_neutral:
        return True, f"NEUTRAL BTC regime permitted by config ({btc_regime.reason})"
    return False, f"Altcoin {sig.side} blocked: BTC 4H is NEUTRAL and btc_allow_neutral is false ({btc_regime.reason})"


# --------------------------------------------------------------------------- #
# Completed 4H-Candle Confirmation for 1H Pullbacks (Phase 2C)
# --------------------------------------------------------------------------- #
def eval_4h_pullback_confirmation(df_4h: pd.DataFrame | None, side: str, as_of_ts: int,
                                 mode: str = "regime", max_staleness_ms: int | None = None) -> tuple[bool, str]:
    """Validates higher-timeframe 4H trend confirmation using strictly completed 4H candles (ts + 4h <= as_of_ts).
    - Long (pullback):
        - 'regime' (default): 4H Close > EMA50 and EMA50 > EMA200
        - 'ema50': 4H Close > EMA50
    - Short (short_pullback or regime_switch pullback leg):
        - 'regime' (default): 4H Close < EMA50 and EMA50 < EMA200
        - 'ema50': 4H Close < EMA50
    """
    if df_4h is None or len(df_4h) < 210:
        return False, f"Insufficient 4H candle history for confirmation (requires 210+, got {len(df_4h) if df_4h is not None else 0})"

    tf_4h = TF_MS["4h"]
    df = df_4h.copy()
    if "ema50" not in df.columns:
        df["ema50"] = ema(df["close"], 50)
    if "ema200" not in df.columns:
        df["ema200"] = ema(df["close"], 200)

    # Strictly completed 4H candles only
    df_completed = df[df["ts"] + tf_4h <= as_of_ts]
    if len(df_completed) < 210:
        return False, f"Insufficient completed 4H candles ({len(df_completed)} < 210)"

    last = df_completed.iloc[-1]
    completed_close_ts = int(last["ts"]) + tf_4h

    # Staleness check (e.g. within 2 completed 4H candles = 8 hours)
    if max_staleness_ms is not None and (as_of_ts - completed_close_ts) > max_staleness_ms:
        return False, f"Completed 4H candle is stale (closed {fmt_ts(completed_close_ts)} UTC)"

    close = float(last["close"])
    ema50 = float(last["ema50"])
    ema200 = float(last["ema200"])

    if mode == "regime":
        if side == "LONG":
            if close > ema50 and ema50 > ema200:
                return True, f"4H Bullish (Close {close:.2f} > EMA50 {ema50:.2f} > EMA200 {ema200:.2f})"
            return False, f"4H not bullish (Close={close:.2f}, EMA50={ema50:.2f}, EMA200={ema200:.2f})"
        else:
            if close < ema50 and ema50 < ema200:
                return True, f"4H Bearish (Close {close:.2f} < EMA50 {ema50:.2f} < EMA200 {ema200:.2f})"
            return False, f"4H not bearish (Close={close:.2f}, EMA50={ema50:.2f}, EMA200={ema200:.2f})"
    elif mode == "ema50":
        if side == "LONG":
            if close > ema50:
                return True, f"4H Close {close:.2f} > EMA50 {ema50:.2f}"
            return False, f"4H Close {close:.2f} <= EMA50 {ema50:.2f}"
        else:
            if close < ema50:
                return True, f"4H Close {close:.2f} < EMA50 {ema50:.2f}"
            return False, f"4H Close {close:.2f} >= EMA50 {ema50:.2f}"
    return True, "Unknown mode, permitted"


def is_signal_allowed_by_4h_confirmation(cfg: Config, sig: Signal, df_4h: pd.DataFrame | None, as_of_ts: int) -> tuple[bool, str]:
    if not cfg.pullback_4h_confirm:
        return True, "4H confirmation disabled"
    return eval_4h_pullback_confirmation(
        df_4h, sig.side, as_of_ts, mode=cfg.pullback_4h_mode, max_staleness_ms=TF_MS["4h"] * 2
    )


# --------------------------------------------------------------------------- #
# Journal (SQLite)
# --------------------------------------------------------------------------- #
SCHEMA = """
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy TEXT NOT NULL, symbol TEXT NOT NULL, timeframe TEXT NOT NULL,
    signal_ts INTEGER NOT NULL, entry_ts INTEGER NOT NULL,
    entry_price REAL NOT NULL, stop REAL NOT NULL, cur_stop REAL, target REAL NOT NULL,
    qty REAL NOT NULL, notional REAL NOT NULL, risk_amt REAL NOT NULL, entry_fee REAL NOT NULL,
    reason TEXT, side TEXT NOT NULL DEFAULT 'LONG',
    status TEXT NOT NULL DEFAULT 'OPEN',
    exit_ts INTEGER, exit_price REAL, exit_reason TEXT, outcome TEXT,
    pnl REAL, r_multiple REAL, bars_held INTEGER
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_trade ON trades(strategy, symbol, signal_ts);
CREATE TABLE IF NOT EXISTS scans (
    strategy TEXT NOT NULL, symbol TEXT NOT NULL, ts INTEGER NOT NULL, candle_ts INTEGER,
    price REAL, status TEXT NOT NULL, passed INTEGER, total INTEGER, checks TEXT,
    PRIMARY KEY (strategy, symbol)
);
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS market_candles (
    symbol TEXT NOT NULL, timeframe TEXT NOT NULL, ts INTEGER NOT NULL,
    open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL, volume REAL NOT NULL,
    ema50 REAL, ema200 REAL, rsi REAL, adx REAL, atr REAL,
    PRIMARY KEY (symbol, timeframe, ts)
);
"""


def connect(path: str) -> sqlite3.Connection:
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    cols = [r[1] for r in con.execute("PRAGMA table_info(trades)")]
    if "side" not in cols:
        con.execute("ALTER TABLE trades ADD COLUMN side TEXT NOT NULL DEFAULT 'LONG'")
        con.commit()
    if "cur_stop" not in cols:
        con.execute("ALTER TABLE trades ADD COLUMN cur_stop REAL")
        con.execute("UPDATE trades SET cur_stop = stop WHERE cur_stop IS NULL")
        con.commit()
    try:
        from src.ai_desk.shadow import init_ai_desk_db
        init_ai_desk_db(con)
    except Exception as e:
        log.debug("AI Desk DB init skipped: %s", e)
    return con


def strategy_equity(con, cfg: Config, strategy: str) -> float:
    r = con.execute(
        "SELECT COALESCE(SUM(pnl),0) FROM trades WHERE strategy=? AND status='CLOSED'", (strategy,)
    ).fetchone()
    return cfg.start_equity + r[0]


def open_notional(con, strategy: str) -> float:
    r = con.execute(
        "SELECT COALESCE(SUM(notional),0) FROM trades WHERE strategy=? AND status='OPEN'", (strategy,)
    ).fetchone()
    return r[0]


def open_same_side_count(con, strategy: str, side: str) -> int:
    r = con.execute(
        "SELECT COUNT(*) FROM trades WHERE strategy=? AND status='OPEN' AND side=?", (strategy, side)
    ).fetchone()
    return int(r[0])


def gapped(side: str, o: float, stop: float, target: float) -> bool:
    """True if the entry price is already beyond the stop or the target (setup invalidated)."""
    return (o <= stop or o >= target) if side == "LONG" else (o >= stop or o <= target)


def entry_fill(side: str, o: float, cfg: Config) -> float:
    return o * (1 + cfg.slippage) if side == "LONG" else o * (1 - cfg.slippage)


def size_position(cfg: Config, equity: float, open_notional_: float, fill: float, stop: float, side: str = "LONG"):
    """Size to estimated stop-loss risk including entry/exit fees and adverse slippage."""
    long = side == "LONG"
    price_risk = (fill - stop) if long else (stop - fill)
    if price_risk <= 0 or equity <= 0:
        return None

    # Estimate a stop fill with adverse slippage, then include fees on both sides.
    stop_fill = stop * ((1 - cfg.slippage) if long else (1 + cfg.slippage))
    price_loss_per_unit = (fill - stop_fill) if long else (stop_fill - fill)
    entry_fee_per_unit = fill * cfg.fee
    exit_fee_per_unit = stop_fill * cfg.fee
    estimated_loss_per_unit = price_loss_per_unit + entry_fee_per_unit + exit_fee_per_unit
    if estimated_loss_per_unit <= 0:
        return None

    qty = equity * cfg.risk_pct / estimated_loss_per_unit
    cap = min(cfg.max_pos_pct * equity, equity - open_notional_)
    if cap <= 0:
        return None
    if qty * fill > cap:
        qty = cap / fill
    notional = qty * fill
    if notional < cfg.min_notional:
        return None
    return qty, notional, qty * estimated_loss_per_unit


def open_position(con, cfg: Config, sig: Signal, next_open: float, sizing_multiplier: float = 1.0) -> sqlite3.Row | None:
    """Enter at the NEXT candle's open (plus adverse slippage). Enforces correlation cap."""
    if open_same_side_count(con, sig.strategy, sig.side) >= cfg.max_same_side:
        return None
    if gapped(sig.side, next_open, sig.stop, sig.target):
        return None
    fill = entry_fill(sig.side, next_open, cfg)
    sz = size_position(cfg, strategy_equity(con, cfg, sig.strategy), open_notional(con, sig.strategy),
                       fill, sig.stop, sig.side)
    if sz is None:
        return None
    qty, notional, risk_amt = sz
    if sizing_multiplier != 1.0:
        qty = qty * sizing_multiplier
        notional = qty * fill
        risk_amt = risk_amt * sizing_multiplier
        if notional < cfg.min_notional:
            return None
    entry_ts = sig.signal_ts + TF_MS[cfg.timeframe]
    cur = con.execute(
        """INSERT OR IGNORE INTO trades
           (strategy,symbol,timeframe,signal_ts,entry_ts,entry_price,stop,cur_stop,target,qty,notional,
            risk_amt,entry_fee,reason,side)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (sig.strategy, sig.symbol, cfg.timeframe, sig.signal_ts, entry_ts, fill, sig.stop, sig.stop,
         sig.target, qty, notional, risk_amt, notional * cfg.fee, sig.reason, sig.side),
    )
    if cur.rowcount == 0:
        return None
    return con.execute("SELECT * FROM trades WHERE id=?", (cur.lastrowid,)).fetchone()


def simulate_exit(side, entry_price, stop, target, qty, entry_fee, risk_amt, candles, cfg: Config, strategy: str = "",
                  cur_stop: float | None = None, stop_state: dict | None = None):
    """Unified exit routine for live and backtest.
    - Pessimistic intrabar order: checks stop before target.
    - Ratchets stop to breakeven + fees once unrealized profit reaches exit_be_r (default 1.2R).
    - Trails stop via ATR once profit reaches exit_trail_r (if enabled). Never loosens stop.
    - Trails stop at prior 20-bar low (ll20) for 'trend' strategy and doubles its max hold window."""
    long = side == "LONG"
    if cur_stop is not None:
        active_stop = max(float(stop), float(cur_stop)) if long else min(float(stop), float(cur_stop))
    else:
        active_stop = float(stop)
    init_risk = (entry_price - float(stop)) if long else (float(stop) - entry_price)
    fee_buffer = entry_price * (2 * cfg.fee + cfg.slippage)
    max_hold = cfg.max_bars * 2 if strategy == "trend" else cfg.max_bars

    for bars, row in enumerate(candles.itertuples(index=False), start=1):
        close_ts = int(row.ts) + TF_MS[cfg.timeframe]
        if long and row.low <= active_stop:
            exit_px, reason = min(active_stop, row.open) * (1 - cfg.slippage), "STOP"
        elif not long and row.high >= active_stop:
            exit_px, reason = max(active_stop, row.open) * (1 + cfg.slippage), "STOP"
        elif long and row.high >= target:
            exit_px, reason = max(target, row.open) * (1 - cfg.slippage), "TARGET"
        elif not long and row.low <= target:
            exit_px, reason = min(target, row.open) * (1 + cfg.slippage), "TARGET"
        elif bars >= max_hold:
            exit_px, reason = row.close * ((1 - cfg.slippage) if long else (1 + cfg.slippage)), "TIME"
        else:
            # Stage 1: Breakeven ratchet (includes round-trip fees + slippage)
            if init_risk > 0 and cfg.exit_be_r > 0:
                if long and (row.high - entry_price) >= cfg.exit_be_r * init_risk:
                    active_stop = max(active_stop, entry_price + fee_buffer)
                elif not long and (entry_price - row.low) >= cfg.exit_be_r * init_risk:
                    active_stop = min(active_stop, entry_price - fee_buffer)

            # Stage 2: ATR Trailing (completed candles, never loosens stop)
            if init_risk > 0 and cfg.exit_trail_r > 0:
                atr_val = getattr(row, "atr", 0.0)
                if not math.isnan(atr_val) and atr_val > 0:
                    if long and (row.high - entry_price) >= cfg.exit_trail_r * init_risk:
                        trail_px = float(row.close) - cfg.exit_trail_atr_mult * float(atr_val)
                        active_stop = max(active_stop, trail_px)
                    elif not long and (entry_price - row.low) >= cfg.exit_trail_r * init_risk:
                        trail_px = float(row.close) + cfg.exit_trail_atr_mult * float(atr_val)
                        active_stop = min(active_stop, trail_px)

            # Stage 3: Strategy-specific rules (trend ll20 trailing)
            if strategy == "trend" and long and hasattr(row, "ll20") and not math.isnan(row.ll20):
                active_stop = max(active_stop, float(row.ll20))

            if stop_state is not None:
                stop_state["cur_stop"] = active_stop
            continue

        if stop_state is not None:
            stop_state["cur_stop"] = active_stop

        gross = (exit_px - entry_price) * qty if long else (entry_price - exit_px) * qty
        pnl = gross - entry_fee - exit_px * qty * cfg.fee
        return {"exit_ts": close_ts, "exit_price": float(exit_px), "exit_reason": reason, "pnl": float(pnl),
                "r_multiple": float(pnl / risk_amt) if risk_amt > 0 else 0.0,
                "outcome": "WIN" if pnl > 0 else "LOSS", "bars_held": bars, "cur_stop": float(active_stop)}

    if stop_state is not None:
        stop_state["cur_stop"] = active_stop
    return None


def find_exit(trade: sqlite3.Row, candles: pd.DataFrame, cfg: Config, stop_state: dict | None = None):
    after = candles[candles["ts"] > trade["signal_ts"]]
    init_stop = float(trade["stop"])
    db_stop = float(trade["cur_stop"]) if "cur_stop" in trade.keys() and trade["cur_stop"] is not None else init_stop
    cur_stop = max(init_stop, db_stop) if trade["side"] == "LONG" else min(init_stop, db_stop)
    return simulate_exit(trade["side"], trade["entry_price"], init_stop, trade["target"], trade["qty"],
                         trade["entry_fee"], trade["risk_amt"], after, cfg, trade["strategy"],
                         cur_stop=cur_stop, stop_state=stop_state)


def close_position(con, trade: sqlite3.Row, res: dict):
    cur_stop_val = res.get("cur_stop", trade["stop"])
    con.execute(
        """UPDATE trades SET status='CLOSED', cur_stop=?, exit_ts=?, exit_price=?, exit_reason=?, outcome=?,
           pnl=?, r_multiple=?, bars_held=? WHERE id=?""",
        (cur_stop_val, res["exit_ts"], res["exit_price"], res["exit_reason"], res["outcome"], res["pnl"],
         res["r_multiple"], res["bars_held"], trade["id"]),
    )
    return res["outcome"], res["pnl"], res["r_multiple"]


# --------------------------------------------------------------------------- #
# Event logging
# --------------------------------------------------------------------------- #
def log_event(con, kind: str, text: str) -> None:
    con.execute("INSERT INTO events (ts, kind, text) VALUES (?,?,?)", (now_ms(), kind, text))
    con.execute("DELETE FROM events WHERE id <= (SELECT MAX(id) FROM events) - 300")


# --------------------------------------------------------------------------- #
# Telegram Bot & Interactive Controls (Phase 2D)
# --------------------------------------------------------------------------- #
_PENDING_CONFIRMATIONS: dict[str, dict] = {}


def send_telegram_message(token: str, chat_id: str | int, text: str) -> bool:
    if not (token and chat_id):
        return False
    try:
        data = urllib.parse.urlencode({"chat_id": str(chat_id), "text": text}).encode()
        req = urllib.request.Request(f"https://api.telegram.org/bot{token}/sendMessage", data=data)
        urllib.request.urlopen(req, timeout=10).read()
        return True
    except Exception as e:
        log.warning("telegram sendMessage failed: %s", e)
        return False


def notify(text: str) -> None:
    token = os.getenv("TELEGRAM_TOKEN", "")
    chat = os.getenv("TELEGRAM_CHAT_ID", "")
    if token and chat:
        send_telegram_message(token, chat, text)


def get_telegram_updates(token: str, offset: int | None = None, timeout: int = 0) -> list[dict]:
    if not token:
        return []
    try:
        params: dict[str, str | int] = {"timeout": timeout}
        if offset is not None:
            params["offset"] = offset
        qs = urllib.parse.urlencode(params)
        url = f"https://api.telegram.org/bot{token}/getUpdates?{qs}"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=timeout + 10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data.get("ok"):
                return data.get("result", [])
    except Exception as e:
        log.warning("telegram getUpdates failed: %s", e)
    return []


def is_telegram_authorized(chat_id: str | int, user_id: str | int | None, cfg: Config) -> bool:
    """Verifies that the sender matches TELEGRAM_CHAT_ID or TELEGRAM_AUTHORIZED_USERS."""
    raw_chats = cfg.telegram_chat_id or os.getenv("TELEGRAM_CHAT_ID", "")
    raw_users = cfg.telegram_authorized_users or os.getenv("TELEGRAM_AUTHORIZED_USERS", "")
    allowed_chats = {s.strip() for s in raw_chats.split(",") if s.strip()}
    allowed_users = {s.strip() for s in raw_users.split(",") if s.strip()}

    if not allowed_chats and not allowed_users:
        return False

    cid_str = str(chat_id).strip()
    uid_str = str(user_id).strip() if user_id is not None else ""

    if allowed_chats and cid_str in allowed_chats:
        return True
    if allowed_users and uid_str in allowed_users:
        return True
    return False


def handle_status_command(cfg: Config, con: sqlite3.Connection) -> str:
    active_strats = ", ".join(active_strategy_names(cfg))
    open_trades = con.execute("SELECT * FROM trades WHERE status='OPEN' ORDER BY id ASC").fetchall()

    last_event = con.execute("SELECT ts, text FROM events WHERE kind='scan' ORDER BY id DESC LIMIT 1").fetchone()
    last_scan_str = fmt_ts(last_event[0]) if last_event else "None"

    lines = [
        "🤖 BOT STATUS: ACTIVE",
        f"• Exchange: {cfg.exchange.upper()}",
        f"• Timeframe: {cfg.timeframe}",
        f"• Active Strategies ({len(active_strategy_names(cfg))}): {active_strats}",
        f"• Open Positions: {len(open_trades)}",
    ]
    if cfg.btc_regime_filter:
        lines.append(f"• BTC 4H Regime Filter: ENABLED (strategies: {cfg.btc_filter_strategies})")
    if cfg.pullback_4h_confirm:
        lines.append(f"• 4H Pullback Confirm: ENABLED (mode: {cfg.pullback_4h_mode})")

    lines.append(f"• Last Cycle: {last_scan_str} UTC\n")

    if not open_trades:
        lines.append("Open Positions: None (0 active)")
    else:
        lines.append("Open Positions:")
        for idx, tr in enumerate(open_trades, 1):
            cur_stop = float(tr["cur_stop"]) if "cur_stop" in tr.keys() and tr["cur_stop"] is not None else float(tr["stop"])
            lines.append(
                f"{idx}. {tr['symbol']} {tr['side']} [{tr['strategy']}]\n"
                f"   Entry: {float(tr['entry_price']):.6g} | Cur Stop: {cur_stop:.6g} | Target: {float(tr['target']):.6g} | Hold: {tr['bars_held']} bars"
            )
    return "\n".join(lines)


def handle_pnl_command(con: sqlite3.Connection, cfg: Config) -> str:
    closed = con.execute("SELECT * FROM trades WHERE status='CLOSED' ORDER BY exit_ts ASC").fetchall()
    open_trades = con.execute("SELECT * FROM trades WHERE status='OPEN'").fetchall()

    if not closed:
        return f"📊 PnL Report: No closed trades recorded so far. (Open positions: {len(open_trades)})"

    tot = len(closed)
    wins = [t for t in closed if (t["pnl"] or 0) > 0]
    losses = [t for t in closed if (t["pnl"] or 0) <= 0]
    total_pnl = sum(t["pnl"] or 0.0 for t in closed)
    gross_win = sum(t["pnl"] for t in wins) if wins else 0.0
    gross_loss = abs(sum(t["pnl"] for t in losses)) if losses else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)
    win_rate = (len(wins) / tot * 100) if tot else 0.0
    avg_r = (sum(t["r_multiple"] or 0.0 for t in closed) / tot) if tot else 0.0

    lines = [
        "📊 PERFORMANCE & PnL REPORT",
        f"• Total Closed Trades: {tot}",
        f"• Win Rate: {win_rate:.1f}% ({len(wins)}W / {len(losses)}L)",
        f"• Net Realized PnL: {total_pnl:+.2f} USDT",
        f"• Profit Factor: {pf:.2f}",
        f"• Expectancy (Avg R): {avg_r:+.2f}R",
        f"• Currently Open Positions: {len(open_trades)}\n",
        "Performance by Strategy:",
    ]
    by_strat: dict[str, list] = {}
    for t in closed:
        by_strat.setdefault(t["strategy"], []).append(t)

    for sname in active_strategy_names(cfg):
        strades = by_strat.get(sname, [])
        stot = len(strades)
        if stot == 0:
            lines.append(f"• {sname:16s}: 0 trades")
            continue
        swins = sum(1 for t in strades if (t["pnl"] or 0) > 0)
        spnl = sum(t["pnl"] or 0.0 for t in strades)
        sgw = sum(t["pnl"] for t in strades if (t["pnl"] or 0) > 0)
        sgl = abs(sum(t["pnl"] for t in strades if (t["pnl"] or 0) <= 0))
        spf = (sgw / sgl) if sgl > 0 else (float("inf") if sgw > 0 else 0.0)
        lines.append(
            f"• {sname:16s}: {stot:2d} tr | WR {swins/stot*100:4.1f}% | PnL {spnl:+7.2f} USDT | PF {spf:4.2f}"
        )
    return "\n".join(lines)


def handle_closeall_command(chat_id: str | int, subcmd: str, cfg: Config, con: sqlite3.Connection, ex=None) -> str:
    cid_str = str(chat_id)
    now_sec = time.time()
    open_trades = con.execute("SELECT * FROM trades WHERE status='OPEN' ORDER BY id ASC").fetchall()

    if subcmd == "cancel":
        if cid_str in _PENDING_CONFIRMATIONS:
            _PENDING_CONFIRMATIONS.pop(cid_str, None)
            log_event(con, "telegram", f"Cancelled /closeall from chat_id={chat_id}")
            con.commit()
            return "❌ Emergency closeall cancelled. All positions remain open."
        return "ℹ️ No pending closeall request to cancel."

    if subcmd == "confirm":
        pending = _PENDING_CONFIRMATIONS.get(cid_str)
        if not pending or now_sec > pending.get("expires_at", 0):
            _PENDING_CONFIRMATIONS.pop(cid_str, None)
            return "❌ No active /closeall confirmation request (timed out or expired). Send /closeall to start again."

        _PENDING_CONFIRMATIONS.pop(cid_str, None)
        if not open_trades:
            return "ℹ️ No open positions to close."

        closed_summaries = []
        total_pnl = 0.0
        now_timestamp = now_ms()

        for tr in open_trades:
            sym = tr["symbol"]
            long = tr["side"] == "LONG"
            raw_px = None
            if ex is not None:
                try:
                    ticker = ex.fetch_ticker(sym)
                    if ticker and ticker.get("last"):
                        raw_px = float(ticker["last"])
                except Exception as e:
                    log.warning("could not fetch live ticker for %s on closeall: %s", sym, e)
            if raw_px is None:
                scan_row = con.execute("SELECT price FROM scans WHERE symbol=? ORDER BY ts DESC LIMIT 1", (sym,)).fetchone()
                raw_px = float(scan_row[0]) if scan_row else float(tr["entry_price"])

            exit_px = raw_px * ((1 - cfg.slippage) if long else (1 + cfg.slippage))
            qty = float(tr["qty"])
            entry_px = float(tr["entry_price"])
            entry_fee = float(tr["entry_fee"]) if "entry_fee" in tr.keys() and tr["entry_fee"] is not None else entry_px * qty * cfg.fee
            risk_amt = float(tr["risk_amt"]) if "risk_amt" in tr.keys() and tr["risk_amt"] is not None else 0.0

            gross = (exit_px - entry_px) * qty if long else (entry_px - exit_px) * qty
            exit_fee = exit_px * qty * cfg.fee
            pnl = gross - entry_fee - exit_fee
            outcome = "WIN" if pnl > 0 else "LOSS"
            r_multiple = (pnl / risk_amt) if risk_amt > 0 else 0.0
            bars_held = tr["bars_held"] if "bars_held" in tr.keys() and tr["bars_held"] is not None else 0
            cur_stop = tr["cur_stop"] if "cur_stop" in tr.keys() and tr["cur_stop"] is not None else tr["stop"]

            con.execute(
                """UPDATE trades SET status='CLOSED', cur_stop=?, exit_ts=?, exit_price=?, exit_reason='MANUAL_TELEGRAM',
                   outcome=?, pnl=?, r_multiple=?, bars_held=? WHERE id=?""",
                (cur_stop, now_timestamp, float(exit_px), outcome, float(pnl), float(r_multiple), bars_held, tr["id"]),
            )
            total_pnl += pnl
            closed_summaries.append(f"• {sym} {tr['side']} [{tr['strategy']}]: {pnl:+.2f} USDT ({outcome} @ {exit_px:.6g})")

        msg_log = f"Closed {len(open_trades)} position(s) via Telegram /closeall (Net PnL: {total_pnl:+.2f} USDT)"
        log_event(con, "telegram_closeall", msg_log)
        con.commit()

        try:
            write_report(cfg, con)
        except Exception as e:
            log.warning("could not write report after closeall: %s", e)

        reply_lines = [
            f"✅ Emergency close complete. Closed {len(open_trades)} position(s):",
            *closed_summaries,
            f"\nTotal Realized PnL: {total_pnl:+.2f} USDT.",
            "Live journal updated.",
        ]
        return "\n".join(reply_lines)

    # Initial /closeall request:
    if not open_trades:
        return "ℹ️ No open positions to close."

    _PENDING_CONFIRMATIONS[cid_str] = {
        "action": "closeall",
        "expires_at": now_sec + 60.0,
        "count": len(open_trades),
    }
    pos_lines = [
        f"• {tr['symbol']} {tr['side']} [{tr['strategy']}] @ {float(tr['entry_price']):.6g}"
        for tr in open_trades
    ]
    return (
        f"⚠️ EMERGENCY CLOSEALL CONFIRMATION REQUESTED\n"
        f"You have {len(open_trades)} open position(s):\n"
        + "\n".join(pos_lines) +
        f"\n\nAre you sure you want to close ALL positions at current market price?\n"
        f"• Reply `/closeall confirm` within 60s to execute.\n"
        f"• Reply `/closeall cancel` to abort."
    )


def handle_telegram_command(cmd_text: str, chat_id: str | int, user_id: str | int | None,
                            cfg: Config, con: sqlite3.Connection, ex=None) -> str:
    raw = cmd_text.strip()
    if not is_telegram_authorized(chat_id, user_id, cfg):
        log.warning("Unauthorized Telegram command '%s' from chat_id=%s, user_id=%s", raw, chat_id, user_id)
        log_event(con, "telegram_unauthorized", f"Blocked command '{raw}' from chat_id={chat_id}, user_id={user_id}")
        con.commit()
        return "⛔ Unauthorized. Your ID is not permitted to control this bot."

    log_event(con, "telegram_command", f"Received command '{raw}' from chat_id={chat_id}, user_id={user_id}")
    con.commit()

    parts = raw.split()
    cmd = parts[0].lower().split("@")[0]  # strip bot username if present, e.g. /status@MyBot

    if cmd == "/status":
        return handle_status_command(cfg, con)
    elif cmd == "/pnl":
        return handle_pnl_command(con, cfg)
    elif cmd == "/closeall":
        subcmd = parts[1].lower() if len(parts) > 1 else ""
        return handle_closeall_command(chat_id, subcmd, cfg, con, ex)
    elif cmd in ("/help", "/start"):
        return (
            "🤖 Crypto Paper Trader Telegram Controls:\n\n"
            "• /status - Bot health, active strategies, and open positions\n"
            "• /pnl - Performance statistics and per-strategy PnL breakdown\n"
            "• /closeall - Emergency market close of all open positions (two-step confirmation)\n"
            "• /help - Display this command reference"
        )
    else:
        return f"❓ Unknown command: {cmd}. Send /help for available commands."


def process_telegram_updates(cfg: Config, con: sqlite3.Connection, ex=None,
                             offset: int | None = None) -> int | None:
    token = cfg.telegram_token or os.getenv("TELEGRAM_TOKEN", "")
    if not token:
        return offset

    # If offset not explicitly passed, load last confirmed offset from meta table
    if offset is None:
        row = con.execute("SELECT v FROM meta WHERE k='tg_offset'").fetchone()
        if row and row[0]:
            try:
                offset = int(row[0])
            except (ValueError, TypeError):
                offset = None

    updates = get_telegram_updates(token, offset=offset, timeout=0)
    latest_offset = offset
    for up in updates:
        up_id = up.get("update_id")
        if up_id is not None:
            latest_offset = up_id + 1
        msg = up.get("message") or up.get("edited_message")
        if not msg:
            continue
        chat_id = msg.get("chat", {}).get("id")
        user_id = msg.get("from", {}).get("id")
        text = msg.get("text", "").strip()
        if text.startswith("/"):
            reply = handle_telegram_command(text, chat_id, user_id, cfg, con, ex)
            send_telegram_message(token, chat_id, reply)

    # Persist updated offset so cycles and restarts never re-process old commands
    if latest_offset is not None and latest_offset != offset:
        con.execute("INSERT OR REPLACE INTO meta (k, v) VALUES ('tg_offset', ?)", (str(latest_offset),))
        con.commit()

    return latest_offset


# --------------------------------------------------------------------------- #
# One trading cycle
# --------------------------------------------------------------------------- #


def save_scan(con, name, symbol, scan: Scan, status, price, candle_ts) -> None:
    con.execute(
        "INSERT OR REPLACE INTO scans VALUES (?,?,?,?,?,?,?,?,?)",
        (name, symbol, now_ms(), candle_ts, price, status, scan.passed, len(scan.checks),
         json.dumps(scan.checks)),
    )


def next_candle_open(raw: pd.DataFrame, candle_ts: int, timeframe: str) -> float | None:
    """Return the exact next candle open, or None if it is not available."""
    expected_ts = candle_ts + TF_MS[timeframe]
    next_rows = raw[raw["ts"] == expected_ts]
    return float(next_rows.iloc[0]["open"]) if not next_rows.empty else None


def run_once(cfg: Config, con: sqlite3.Connection, ex) -> dict:
    if cfg.timeframe not in TF_MS:
        raise SystemExit(f"Unsupported timeframe {cfg.timeframe}")
    tf = TF_MS[cfg.timeframe]
    summary = {"opened": 0, "closed": 0, "errors": 0, "signals": 0}
    ctx = []
    market_frames: dict[str, pd.DataFrame] = {}

    for symbol in cfg.symbols:
        try:
            raw = fetch_candles(ex, symbol, cfg.timeframe, cfg.candles)
        except Exception as e:
            log.error("%s", e)
            summary["errors"] += 1
            log_event(con, "error", f"Could not fetch {symbol} data from {cfg.exchange}")
            continue

        closed = raw[raw["ts"] + tf <= now_ms()].reset_index(drop=True)
        if len(closed) < 2:
            continue
        market_frames[symbol] = closed
        data = add_indicators(closed)
        # Persist a bounded OHLC/indicator window for the interactive decision chart.
        chart_rows = data.tail(120)
        con.executemany(
            """INSERT OR REPLACE INTO market_candles
               (symbol,timeframe,ts,open,high,low,close,volume,ema50,ema200,rsi,adx,atr)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [(symbol, cfg.timeframe, int(r.ts), float(r.open), float(r.high), float(r.low),
              float(r.close), float(r.volume), float(r.ema50), float(r.ema200),
              float(r.rsi), float(r.adx), float(r.atr)) for r in chart_rows.itertuples(index=False)]
        )
        con.execute(
            "DELETE FROM market_candles WHERE symbol=? AND timeframe=? AND ts NOT IN "
            "(SELECT ts FROM market_candles WHERE symbol=? AND timeframe=? ORDER BY ts DESC LIMIT 180)",
            (symbol, cfg.timeframe, symbol, cfg.timeframe),
        )
        price, candle_ts = float(data.iloc[-1]["close"]), int(data.iloc[-1]["ts"])
        con.execute("INSERT OR IGNORE INTO meta VALUES (?,?)",
                    (f"bh:{symbol}", json.dumps({"ts": candle_ts, "price": price})))

        # 1) manage open trades using enriched indicator dataframe (for ll20 trailing and cur_stop persistence)
        for tr in con.execute("SELECT * FROM trades WHERE status='OPEN' AND symbol=?", (symbol,)).fetchall():
            stop_state = {}
            res = find_exit(tr, data, cfg, stop_state=stop_state)
            if res:
                outcome, pnl, r = close_position(con, tr, res)
                summary["closed"] += 1
                msg = f"[{tr['strategy']}] {symbol} {outcome} via {res['exit_reason']}: {pnl:+.2f} ({r:+.2f}R)"
                log.info(msg)
                log_event(con, "close", msg)
                notify(msg)
            elif "cur_stop" in stop_state:
                new_stop = float(stop_state["cur_stop"])
                cur_in_db = float(tr["cur_stop"]) if "cur_stop" in tr.keys() and tr["cur_stop"] is not None else float(tr["stop"])
                if abs(new_stop - cur_in_db) > 1e-6:
                    con.execute("UPDATE trades SET cur_stop=? WHERE id=?", (new_stop, tr["id"]))
                    log.info("[%s] %s stop adjusted: %.6g -> %.6g", tr["strategy"], symbol, cur_in_db, new_stop)

        ctx.append((symbol, raw, data, price, candle_ts))

    # Evaluate BTC 4H regime once per scan cycle if filter is enabled
    btc_regime_info = None
    if cfg.btc_regime_filter:
        btc_4h_raw = None
        if cfg.timeframe == "4h":
            for sym, raw_df, _, _, _ in ctx:
                if sym == cfg.btc_regime_symbol:
                    btc_4h_raw = raw_df
                    break
        if btc_4h_raw is None:
            try:
                btc_4h_raw = fetch_candles(ex, cfg.btc_regime_symbol, "4h", limit=max(cfg.candles, 260))
            except Exception as e:
                log.warning("Could not fetch BTC 4H data for regime filter: %s", e)
                btc_4h_raw = None
        btc_regime_info = eval_btc_regime(btc_4h_raw, as_of_ts=now_ms())

    # 2) scan every strategy AFTER all exits are booked
    sym_4h_cache = {}
    for symbol, raw, data, price, candle_ts in ctx:
        last, prev, n = data.iloc[-1], data.iloc[-2], len(data)
        # Never approximate a next-candle entry with the signal candle's close.
        # If the exchange has not published the next candle yet (or there is a
        # candle gap), wait for the next cycle rather than inventing a fill.
        next_open = next_candle_open(raw, candle_ts, cfg.timeframe)
        for name in active_strategy_names(cfg):
            fn = STRATEGIES[name]
            scan = fn(symbol, last, prev, n)
            busy = con.execute(
                "SELECT 1 FROM trades WHERE status='OPEN' AND strategy=? AND symbol=?", (name, symbol)
            ).fetchone()
            if busy:
                status = "IN_TRADE"
            elif scan.signal is None:
                status = "WAITING"
            elif next_open is None:
                status = "WAITING_NEXT_OPEN"
            else:
                apply_btc_filter = cfg.btc_regime_filter and (
                    cfg.btc_filter_strategies == "all" or name in [s.strip() for s in cfg.btc_filter_strategies.split(",") if s.strip()]
                )
                if apply_btc_filter:
                    allowed, block_reason = is_signal_allowed_by_btc_filter(cfg, scan.signal, btc_regime_info)
                    filter_tag = "BTC 4H regime filter"
                    filter_event_tag = "BTC 4H filter"
                else:
                    allowed, block_reason, filter_tag, filter_event_tag = True, "", "", ""

                # Phase 2C: 4H Candle Confirmation for 1H Pullback entries
                is_pullback_setup = (
                    name in ("pullback", "short_pullback") or
                    (name == "regime_switch" and scan.signal.side == "SHORT")
                )
                if allowed and cfg.pullback_4h_confirm and is_pullback_setup:
                    if symbol not in sym_4h_cache:
                        if cfg.timeframe == "4h":
                            sym_4h_cache[symbol] = raw
                        else:
                            try:
                                sym_4h_cache[symbol] = fetch_candles(ex, symbol, "4h", limit=max(cfg.candles, 260))
                            except Exception as e:
                                log.warning("Could not fetch 4H data for %s: %s", symbol, e)
                                sym_4h_cache[symbol] = None
                    allowed, block_reason = is_signal_allowed_by_4h_confirmation(
                        cfg, scan.signal, sym_4h_cache.get(symbol), as_of_ts=now_ms()
                    )
                    filter_tag = "4H candle confirmation"
                    filter_event_tag = "4H confirmation"

                if not allowed:
                    status = "SKIPPED"
                    scan.checks.append((filter_tag, False, block_reason))
                    log.info("[%s] %s %s blocked by %s: %s", name, symbol, scan.signal.side, filter_event_tag, block_reason)
                    log_event(con, "skip", f"[{name}] {symbol} {scan.signal.side} blocked by {filter_event_tag}: {block_reason}")
                else:
                    summary["signals"] += 1
                    desk_action = "EXECUTE"
                    sizing_multiplier = 1.0
                    if getattr(cfg, "ai_desk_enabled", False):
                        try:
                            from src.ai_desk.orchestrator import deliberate_candidate_signal
                            from src.ai_desk.schemas import CandidateSignal, MarketContext, CandleSummary
                            cand_sig = CandidateSignal(
                                symbol=symbol,
                                strategy=name,
                                side=scan.signal.side,
                                entry_price=float(next_open),
                                stop=float(scan.signal.stop),
                                target=float(scan.signal.target),
                                risk_reward=float(getattr(scan.signal, "risk_reward", 2.0)),
                                atr=float(last.atr),
                                timeframe=cfg.timeframe,
                                timestamp=int(last.ts),
                            )
                            c_summaries = [
                                CandleSummary(ts=int(c.ts), open=float(c.open), high=float(c.high),
                                              low=float(c.low), close=float(c.close), volume=float(c.volume))
                                for c in data.tail(20).itertuples()
                            ]
                            open_pos_rows = con.execute("SELECT symbol, strategy, side, entry_price, qty FROM trades WHERE status='OPEN'").fetchall()
                            open_positions = [{"symbol": r[0], "strategy": r[1], "side": r[2], "entry_price": r[3], "shares": r[4]} for r in open_pos_rows]
                            mkt_ctx = MarketContext(
                                btc_regime=btc_regime_info.regime if btc_regime_info else "NEUTRAL",
                                btc_regime_reason=btc_regime_info.reason if btc_regime_info else "",
                                last_20_candles=c_summaries,
                                open_positions=open_positions,
                                current_equity=float(strategy_equity(con, cfg, name)),
                                available_cash=float(strategy_equity(con, cfg, name)),
                                directional_exposure={
                                    "LONG": sum(1 for o in open_positions if o["side"] == "LONG"),
                                    "SHORT": sum(1 for o in open_positions if o["side"] == "SHORT"),
                                },
                            )
                            fill_est = entry_fill(scan.signal.side, next_open, cfg)
                            sz_est = size_position(cfg, strategy_equity(con, cfg, name), open_notional(con, name), fill_est, scan.signal.stop, scan.signal.side)
                            hypo_qty = sz_est[0] if sz_est else 1.0

                            desk_action, sizing_multiplier, sess_res = deliberate_candidate_signal(
                                cfg=cfg,
                                con=con,
                                signal=cand_sig,
                                context=mkt_ctx,
                                indicators_summary={"rsi": float(last.rsi), "adx": float(last.adx), "atr": float(last.atr), "ema50": float(last.ema50), "ema200": float(last.ema200)},
                                hypothetical_shares=hypo_qty,
                            )
                        except Exception as e:
                            log.error("AI Desk deliberation failed: %s", e)
                            if getattr(cfg, "ai_fail_open", True):
                                desk_action = "FALLBACK_EXECUTE"
                                sizing_multiplier = 1.0
                            else:
                                desk_action = "ERROR_BLOCKED"
                                sizing_multiplier = 0.0

                    if getattr(cfg, "ai_desk_mode", "shadow") == "live" and desk_action in ("VETO", "CIRCUIT_BREAKER", "ERROR_BLOCKED"):
                        status = "SKIPPED"
                        log.info("[%s] %s %s blocked by AI Desk verdict: %s", name, symbol, scan.signal.side, desk_action)
                        log_event(con, "skip", f"[{name}] {symbol} {scan.signal.side} blocked by AI Desk ({desk_action})")
                    else:
                        tr = open_position(con, cfg, scan.signal, next_open, sizing_multiplier=sizing_multiplier)
                        if tr:
                            status = "SIGNAL"
                            summary["opened"] += 1
                            msg = (f"[{name}] {symbol} {tr['side']} @ {tr['entry_price']:.6g} "
                                   f"stop {tr['stop']:.6g} target {tr['target']:.6g} ({scan.signal.reason})")
                            log.info(msg)
                            log_event(con, "open", msg)
                            notify(msg)
                        else:
                            status = "SKIPPED"
                            log_event(con, "skip", f"[{name}] {symbol} signal skipped (max_same_side cap, gapped, or cap reached)")
            save_scan(con, name, symbol, scan, status, price, candle_ts)

    try:
        from src.ai_desk.shadow import update_shadow_trades
        update_shadow_trades(con, cfg, market_frames, simulate_exit_fn=simulate_exit)
    except Exception as e:
        log.debug("Shadow trades exit update skipped: %s", e)

    log_event(con, "scan", f"Scanned {len(cfg.symbols)} coins: {summary['signals']} signal(s), "
                           f"{summary['opened']} opened, {summary['closed']} closed")
    con.commit()
    return summary


# --------------------------------------------------------------------------- #
# Backtest (true bar-by-bar state machine, identical rules to live)
# --------------------------------------------------------------------------- #
PAGE_SIZE = {"okx": 100, "binance": 1000, "kucoin": 1500, "kraken": 720, "bybit": 1000}


def fetch_history(ex, symbol: str, timeframe: str, days: int, exchange_id: str) -> pd.DataFrame:
    step, end = TF_MS[timeframe], now_ms()
    since = end - days * 86_400_000
    page, rows, pages = PAGE_SIZE.get(exchange_id, 300), [], 0
    while since < end and pages < 1500:
        pages += 1
        batch = ex.fetch_ohlcv(symbol, timeframe, since=since, limit=page)
        if not batch:
            break
        rows.extend(batch)
        nxt = int(batch[-1][0]) + step
        if nxt <= since:
            break
        since = nxt
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    if df.empty:
        return df
    df = df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    return df[df["ts"] + step <= end].reset_index(drop=True)


def _step_open_trade(tr: dict, row, close_ts: int, cfg: Config) -> bool:
    """Advances an open backtest trade by one candle. Returns True if the trade closed."""
    tr["bars_held"] += 1
    long = tr["side"] == "LONG"
    cur_stop = tr["cur_stop"]
    target = tr["target"]
    entry_price = tr["entry_price"]

    if long and row.low <= cur_stop:
        exit_px, reason = min(cur_stop, row.open) * (1 - cfg.slippage), "STOP"
    elif not long and row.high >= cur_stop:
        exit_px, reason = max(cur_stop, row.open) * (1 + cfg.slippage), "STOP"
    elif long and row.high >= target:
        exit_px, reason = max(target, row.open) * (1 - cfg.slippage), "TARGET"
    elif not long and row.low <= target:
        exit_px, reason = min(target, row.open) * (1 + cfg.slippage), "TARGET"
    elif tr["bars_held"] >= tr["max_hold"]:
        exit_px, reason = row.close * ((1 - cfg.slippage) if long else (1 + cfg.slippage)), "TIME"
    else:
        init_risk = tr["init_risk"]
        fee_buffer = tr["fee_buffer"]

        # Stage 1: Breakeven ratchet
        if init_risk > 0 and cfg.exit_be_r > 0:
            if long and (row.high - entry_price) >= cfg.exit_be_r * init_risk:
                tr["cur_stop"] = max(tr["cur_stop"], entry_price + fee_buffer)
            elif not long and (entry_price - row.low) >= cfg.exit_be_r * init_risk:
                tr["cur_stop"] = min(tr["cur_stop"], entry_price - fee_buffer)

        # Stage 2: ATR Trailing (completed candles, never loosens stop)
        if init_risk > 0 and cfg.exit_trail_r > 0:
            atr_val = getattr(row, "atr", 0.0)
            if not math.isnan(atr_val) and atr_val > 0:
                if long and (row.high - entry_price) >= cfg.exit_trail_r * init_risk:
                    trail_px = float(row.close) - cfg.exit_trail_atr_mult * float(atr_val)
                    tr["cur_stop"] = max(tr["cur_stop"], trail_px)
                elif not long and (entry_price - row.low) >= cfg.exit_trail_r * init_risk:
                    trail_px = float(row.close) + cfg.exit_trail_atr_mult * float(atr_val)
                    tr["cur_stop"] = min(tr["cur_stop"], trail_px)

        # Stage 3: Strategy-specific rules (trend ll20 trailing)
        if tr["strategy"] == "trend" and long and hasattr(row, "ll20") and not math.isnan(row.ll20):
            tr["cur_stop"] = max(tr["cur_stop"], float(row.ll20))
        return False

    qty = tr["qty"]
    gross = (exit_px - entry_price) * qty if long else (entry_price - exit_px) * qty
    pnl = gross - tr["entry_fee"] - exit_px * qty * cfg.fee
    tr.update({
        "exit_ts": close_ts, "exit_price": float(exit_px), "exit_reason": reason,
        "pnl": float(pnl), "r_multiple": float(pnl / tr["risk_amt"]) if tr["risk_amt"] > 0 else 0.0,
        "outcome": "WIN" if pnl > 0 else "LOSS",
    })
    for k in ("cur_stop", "init_risk", "fee_buffer", "max_hold", "entry_fee"):
        tr.pop(k, None)
    return True


def _force_close_at_end(tr: dict, row, close_ts: int, cfg: Config) -> None:
    """Liquidate a still-open backtest trade at the final available close, with costs."""
    long = tr["side"] == "LONG"
    exit_px = float(row.close) * ((1 - cfg.slippage) if long else (1 + cfg.slippage))
    gross = (exit_px - tr["entry_price"]) * tr["qty"] if long else (tr["entry_price"] - exit_px) * tr["qty"]
    pnl = gross - tr["entry_fee"] - exit_px * tr["qty"] * cfg.fee
    tr.update({
        "exit_ts": close_ts,
        "exit_price": float(exit_px),
        "exit_reason": "END_OF_DATA",
        "pnl": float(pnl),
        "r_multiple": float(pnl / tr["risk_amt"]) if tr["risk_amt"] > 0 else 0.0,
        "outcome": "WIN" if pnl > 0 else "LOSS",
    })
    for key in ("cur_stop", "init_risk", "fee_buffer", "max_hold", "entry_fee"):
        tr.pop(key, None)


def portfolio_backtest(cfg: Config, frames: dict[str, pd.DataFrame], btc_4h_frame: pd.DataFrame | None = None,
                       frames_4h: dict[str, pd.DataFrame] | None = None):
    """Replays history candle-by-candle without look-ahead pre-computation."""
    tf = TF_MS[cfg.timeframe]
    data = {}
    for sym, df in frames.items():
        if len(df) >= 260:
            d = add_indicators(df).reset_index(drop=True)
            recs = [SimpleNamespace(**r) for r in d.to_dict("records")]
            data[sym] = (d, recs, {int(t): i for i, t in enumerate(d["ts"])})
    if not data:
        return [], None
    trade_from = max(int(d["ts"].iloc[210]) for d, _, _ in data.values())
    times = sorted({int(t) for d, _, _ in data.values() for t in d["ts"] if t >= trade_from})
    realized = {k: 0.0 for k in STRATEGIES}
    equity_curves = {k: [(trade_from, cfg.start_equity)] for k in STRATEGIES}
    # Keep the latest observed close per symbol so missing candles do not
    # temporarily erase an open position from the portfolio equity estimate.
    last_close_by_symbol = {}
    open_, done = [], []

    # Prepare BTC 4H data for regime filter if enabled
    btc_4h_data = None
    blocked_by_regime = {"total": 0, "by_strategy": {}, "by_symbol": {}}
    if cfg.btc_regime_filter:
        btc_raw = btc_4h_frame if btc_4h_frame is not None else frames.get(cfg.btc_regime_symbol)
        if btc_raw is not None and len(btc_raw) >= 210:
            if cfg.timeframe == "4h" and btc_4h_frame is None:
                btc_4h_df = btc_raw
            elif btc_4h_frame is not None:
                btc_4h_df = btc_4h_frame
            else:
                btc_4h_df = resample_to_4h(btc_raw)
            if len(btc_4h_df) >= 210:
                btc_d = btc_4h_df.copy()
                if "ema50" not in btc_d.columns:
                    btc_d["ema50"] = ema(btc_d["close"], 50)
                if "ema200" not in btc_d.columns:
                    btc_d["ema200"] = ema(btc_d["close"], 200)
                btc_d["close_ts"] = btc_d["ts"] + TF_MS["4h"]
                btc_4h_data = btc_d

    # Prepare 4H data for pullback confirmation if enabled (Phase 2C)
    data_4h = {}
    blocked_by_4h_confirm = {"total": 0, "by_strategy": {}, "by_symbol": {}}
    if cfg.pullback_4h_confirm:
        for sym, df_1h in frames.items():
            if frames_4h is not None and sym in frames_4h and len(frames_4h[sym]) >= 210:
                d4 = frames_4h[sym].copy()
            else:
                d4 = resample_to_4h(df_1h)
            if len(d4) >= 210:
                if "ema50" not in d4.columns:
                    d4["ema50"] = ema(d4["close"], 50)
                if "ema200" not in d4.columns:
                    d4["ema200"] = ema(d4["close"], 200)
                d4["close_ts"] = d4["ts"] + TF_MS["4h"]
                data_4h[sym] = d4

    for t in times:
        now_t = t + tf
        # 1) Step all active trades on candle `t` (which just closed at `now_t`)
        keep = []
        for tr in open_:
            _, recs, pos = data[tr["symbol"]]
            idx = pos.get(t)
            if idx is not None and _step_open_trade(tr, recs[idx], now_t, cfg):
                realized[tr["strategy"]] += tr["pnl"]
                done.append(tr)
            else:
                keep.append(tr)
        open_ = keep

        # Keep the latest completed close for symbols with no candle at this timestamp.
        for sym, (_, recs, pos) in data.items():
            idx = pos.get(t)
            if idx is not None:
                last_close_by_symbol[sym] = float(recs[idx].close)

        # Determine BTC 4H regime as of now_t (only completed 4H candles)
        btc_regime_info = None
        if cfg.btc_regime_filter:
            if btc_4h_data is not None:
                close_arr = btc_4h_data["close_ts"].to_numpy()
                idx = int(np.searchsorted(close_arr, now_t, side="right")) - 1
                if idx >= 209:
                    sub = btc_4h_data.iloc[:idx + 1]
                    btc_regime_info = eval_btc_regime(sub, as_of_ts=now_t)
                else:
                    btc_regime_info = BtcRegimeInfo("INSUFFICIENT", None, None, None, None,
                                                    "Insufficient completed BTC 4H candles", False)
            else:
                btc_regime_info = BtcRegimeInfo("MISSING", None, None, None, None,
                                                "No BTC data available", False)

        # 2) Scan for new entries filling at candle `t + tf` open (`recs[i + 1].open`)
        for sym, (d, recs, pos) in data.items():
            i = pos.get(t)
            if i is None or i + 1 >= len(recs):
                continue
            for name in active_strategy_names(cfg):
                fn = STRATEGIES[name]
                if any(o["strategy"] == name and o["symbol"] == sym for o in open_):
                    continue
                sig = fn(sym, recs[i], recs[i - 1], i + 1).signal
                if sig is None:
                    continue
                apply_btc_filter = cfg.btc_regime_filter and (
                    cfg.btc_filter_strategies == "all" or name in [s.strip() for s in cfg.btc_filter_strategies.split(",") if s.strip()]
                )
                if apply_btc_filter:
                    allowed, _ = is_signal_allowed_by_btc_filter(cfg, sig, btc_regime_info)
                    if not allowed:
                        blocked_by_regime["total"] += 1
                        blocked_by_regime["by_strategy"][name] = blocked_by_regime["by_strategy"].get(name, 0) + 1
                        blocked_by_regime["by_symbol"][sym] = blocked_by_regime["by_symbol"].get(sym, 0) + 1
                        continue

                # Phase 2C: 4H Candle Confirmation for 1H Pullback entries
                is_pullback_setup = (
                    name in ("pullback", "short_pullback") or
                    (name == "regime_switch" and sig.side == "SHORT")
                )
                if cfg.pullback_4h_confirm and is_pullback_setup:
                    d4 = data_4h.get(sym)
                    if d4 is not None:
                        close_arr = d4["close_ts"].to_numpy()
                        idx_4h = int(np.searchsorted(close_arr, now_t, side="right")) - 1
                        if idx_4h >= 209:
                            sub_4h = d4.iloc[:idx_4h + 1]
                            ok, _ = eval_4h_pullback_confirmation(
                                sub_4h, sig.side, as_of_ts=now_t, mode=cfg.pullback_4h_mode
                            )
                        else:
                            ok = False
                    else:
                        ok = False
                    if not ok:
                        blocked_by_4h_confirm["total"] += 1
                        blocked_by_4h_confirm["by_strategy"][name] = blocked_by_4h_confirm["by_strategy"].get(name, 0) + 1
                        blocked_by_4h_confirm["by_symbol"][sym] = blocked_by_4h_confirm["by_symbol"].get(sym, 0) + 1
                        continue
                if sum(1 for o in open_ if o["strategy"] == name and o["side"] == sig.side) >= cfg.max_same_side:
                    continue
                raw_entry = recs[i + 1].open
                if gapped(sig.side, raw_entry, sig.stop, sig.target):
                    continue
                fill = entry_fill(sig.side, raw_entry, cfg)
                taken = sum(o["notional"] for o in open_ if o["strategy"] == name)
                sz = size_position(cfg, cfg.start_equity + realized[name], taken, fill, sig.stop, sig.side)
                if sz is None:
                    continue
                qty, notional, risk_amt = sz
                long = sig.side == "LONG"
                open_.append({
                    "strategy": name, "side": sig.side, "symbol": sym, "signal_ts": sig.signal_ts,
                    "entry_ts": now_t, "entry_price": fill, "stop": sig.stop, "cur_stop": float(sig.stop),
                    "target": sig.target, "qty": qty, "notional": notional, "risk_amt": risk_amt,
                    "entry_fee": notional * cfg.fee,
                    "init_risk": (fill - sig.stop) if long else (sig.stop - fill),
                    "fee_buffer": fill * (2 * cfg.fee + cfg.slippage),
                    "max_hold": cfg.max_bars * 2 if name == "trend" else cfg.max_bars,
                    "bars_held": 0,
                })

        # Record equity after next-open entries are added. Newly opened positions
        # are marked from their fill price at this timestamp, so their entry fee
        # and estimated liquidation costs are visible immediately.
        for name in STRATEGIES:
            unrealized = 0.0
            for tr in open_:
                if tr["strategy"] != name:
                    continue
                mark_px = (tr["entry_price"] if tr["entry_ts"] == now_t
                           else last_close_by_symbol.get(tr["symbol"]))
                if mark_px is None:
                    continue
                exit_px = mark_px * ((1 - cfg.slippage) if tr["side"] == "LONG" else (1 + cfg.slippage))
                gross = ((exit_px - tr["entry_price"]) * tr["qty"] if tr["side"] == "LONG"
                         else (tr["entry_price"] - exit_px) * tr["qty"])
                unrealized += gross - tr["entry_fee"] - exit_px * tr["qty"] * cfg.fee
            equity_curves[name].append((now_t, cfg.start_equity + realized[name] + unrealized))

    # Do not silently omit positions that remain open when the historical data ends.
    for tr in open_:
        _, recs, _ = data[tr["symbol"]]
        final_row = recs[-1]
        _force_close_at_end(tr, final_row, int(final_row.ts) + tf, cfg)
        realized[tr["strategy"]] += tr["pnl"]
        done.append(tr)

    end_ts = int(max(d["ts"].iloc[-1] for d, _, _ in data.values())) + tf
    for name in STRATEGIES:
        equity_curves[name].append((end_ts, cfg.start_equity + realized[name]))

    return done, {"data": data, "trade_from": trade_from, "end": end_ts, "equity_curves": equity_curves,
                  "blocked_by_btc_regime": blocked_by_regime,
                  "blocked_by_4h_confirm": blocked_by_4h_confirm}


def _buy_hold(data: dict, t0: int, t1: int, cfg: Config) -> float:
    """Average fully-invested buy-and-hold return, including modeled round-trip costs."""
    rets = []
    for d, _, _ in data.values():
        ts = d["ts"].to_numpy()
        i0 = min(int(np.searchsorted(ts, t0, side="left")), len(ts) - 1)
        i1 = max(int(np.searchsorted(ts, t1, side="left")) - 1, 0)
        entry = float(d["open"].iloc[i0]) * (1 + cfg.slippage)
        exit_ = float(d["close"].iloc[i1]) * (1 - cfg.slippage)
        # Initial capital covers both the entry notional and its fee.
        qty = 1.0 / (entry * (1 + cfg.fee))
        final_equity = qty * exit_ * (1 - cfg.fee)
        rets.append(final_equity - 1.0)
    return float(np.mean(rets))


def _walk_forward(cfg: Config, frames: dict[str, pd.DataFrame], fold_days: int = 90) -> dict:
    """Evaluate fixed strategy rules in chronological, non-overlapping test windows.

    Each fold gets only prior candles for indicator warmup and candles through that
    fold's end for trading. This is a fixed-rule out-of-sample consistency check,
    not parameter training or a guarantee of future performance.
    """
    usable = [df for df in frames.values() if len(df) >= 260]
    if not usable:
        return {"fold_days": fold_days, "folds": []}
    tf = TF_MS[cfg.timeframe]
    earliest = max(int(df["ts"].iloc[210]) for df in usable)
    latest = min(int(df["ts"].iloc[-1]) for df in usable)
    step = fold_days * 86_400_000
    folds = []
    fold_start = earliest
    while fold_start < latest:
        fold_end = min(fold_start + step, latest + tf)
        sliced = {}
        for symbol, df in frames.items():
            if len(df) < 260:
                continue
            ts = df["ts"].to_numpy()
            start_idx = max(int(np.searchsorted(ts, fold_start, side="left")) - 210, 0)
            # Exclude the boundary candle so a next-open entry cannot be
            # counted in both adjacent evaluation folds.
            end_idx = min(int(np.searchsorted(ts, fold_end, side="left")), len(df))
            chunk = df.iloc[start_idx:end_idx].copy().reset_index(drop=True)
            if len(chunk) >= 260:
                sliced[symbol] = chunk
        trades, meta = portfolio_backtest(cfg, sliced)
        if meta:
            # The portfolio engine begins after the indicator warmup; record its
            # actual test window so gaps in symbol histories are visible.
            actual_start = int(meta["trade_from"])
            actual_end = int(meta["end"])
            if actual_start < fold_end and actual_end > fold_start:
                strategies = {}
                eval_start = max(fold_start, actual_start)
                eval_end = min(fold_end, actual_end)
                for name in STRATEGIES:
                    # Attribute only trades opened in this evaluation fold. The
                    # engine currently starts after indicator warmup, but keeping
                    # this boundary explicit protects the report from future
                    # changes to portfolio_backtest's warmup behavior.
                    # Each fold is simulated from fresh starting equity and
                    # open positions are force-liquidated at the slice end. Count
                    # trades opened in the evaluation window, and calculate return
                    # from the same boundary-adjusted equity curve used for DD.
                    mine = [
                        t for t in trades
                        if t["strategy"] == name
                        and eval_start <= int(t["entry_ts"]) < eval_end
                    ]
                    curve_points = [
                        (int(stamp), float(value))
                        for stamp, value in meta["equity_curves"][name]
                        if eval_start <= int(stamp) <= eval_end
                    ]
                    curve = [value for _, value in curve_points]
                    stats = compute_stats(pd.DataFrame(mine), cfg.start_equity,
                                          mark_to_market_curve=curve)
                    start_equity = curve[0] if curve else cfg.start_equity
                    end_equity = curve[-1] if curve else cfg.start_equity
                    pf = stats["profit_factor"]
                    strategies[name] = {
                        "trades": stats["trades"],
                        "return_pct": (end_equity / start_equity - 1.0) if start_equity else 0.0,
                        "profit_factor": "inf" if pf == float("inf") else pf,
                        "max_dd": stats["max_dd"],
                        "expectancy_r": stats["expectancy_r"],
                    }
                folds.append({
                    "from": fmt_ts(max(fold_start, actual_start)),
                    "to": fmt_ts(min(fold_end, actual_end)),
                    "strategies": strategies,
                })
        fold_start += step
    return {"fold_days": fold_days, "folds": folds}


def _cost_stress(cfg: Config, frames: dict[str, pd.DataFrame], multipliers=(1.5, 2.0)) -> dict:
    """Re-run the same history with higher fees and slippage; never tune signals on these results."""
    report = {}
    for multiplier in multipliers:
        stressed_cfg = replace(cfg, fee=cfg.fee * multiplier, slippage=cfg.slippage * multiplier)
        trades, meta = portfolio_backtest(stressed_cfg, frames)
        if not meta:
            report[f"{multiplier:g}x_costs"] = {}
            continue
        per_strategy = {}
        for name in STRATEGIES:
            mine = [trade for trade in trades if trade["strategy"] == name]
            curve = [value for _, value in meta["equity_curves"][name]]
            stats = compute_stats(pd.DataFrame(mine), stressed_cfg.start_equity, mark_to_market_curve=curve)
            pf = stats["profit_factor"]
            per_strategy[name] = {
                "trades": stats["trades"],
                "return_pct": stats["return_pct"],
                "profit_factor": ("inf" if pf == float("inf") else pf),
                "max_dd": stats["max_dd"],
                "expectancy_r": stats["expectancy_r"],
            }
        report[f"{multiplier:g}x_costs"] = {
            "fee": stressed_cfg.fee,
            "slippage": stressed_cfg.slippage,
            "strategies": per_strategy,
        }
    return report


def _clean(st: dict) -> dict:
    out = {}
    for k, v in st.items():
        if k == "curve":
            continue
        v = float(v) if isinstance(v, (np.floating, float)) else v
        out[k] = ("inf" if v > 0 else 0.0) if isinstance(v, float) and not math.isfinite(v) else v
    return out


def run_backtest(cfg: Config, ex) -> dict:
    tf = TF_MS[cfg.timeframe]
    frames, coverage = {}, {}
    expected = (cfg.backtest_days + 10) * 86_400_000 / tf
    for sym in cfg.symbols:
        try:
            log.info("downloading history for %s ...", sym)
            frames[sym] = fetch_history(ex, sym, cfg.timeframe, cfg.backtest_days + 10, cfg.exchange)
            h = frames[sym]
            coverage[sym] = {"candles": len(h), "complete": round(len(h) / expected, 2),
                             "from": fmt_ts(h["ts"].iloc[0]) if len(h) else "-",
                             "to": fmt_ts(h["ts"].iloc[-1]) if len(h) else "-"}
        except Exception as e:
            log.error("history failed for %s: %s", sym, e)
            coverage[sym] = {"candles": 0, "complete": 0, "from": "-", "to": "-", "error": str(e)[:120]}
    btc_4h_frame = None
    if cfg.btc_regime_filter and cfg.timeframe != "4h":
        try:
            log.info("downloading 4H history for BTC regime filter ...")
            btc_4h_frame = fetch_history(ex, cfg.btc_regime_symbol, "4h", cfg.backtest_days + 45, cfg.exchange)
        except Exception as e:
            log.warning("could not fetch 4H BTC history for filter: %s", e)
    trades, meta = portfolio_backtest(cfg, frames, btc_4h_frame=btc_4h_frame)
    res = {"generated_at": now_ms(), "exchange": cfg.exchange, "timeframe": cfg.timeframe,
           "days": cfg.backtest_days, "fee": cfg.fee, "slippage": cfg.slippage,
           "start_equity": cfg.start_equity, "coverage": coverage, "strategies": {}, "benchmark": None,
           "notes": [
               "Simulated history, not a forecast. Costs: exchange fee and slippage on both sides.",
               "Entry is at the next candle's open plus slippage; if stop and target are inside one candle, the stop is assumed first.",
               f"One shared account per strategy, max {cfg.max_same_side} concurrent same-side trades, +1.2R breakeven ratchet.",
               "Candle data cannot show order-book depth, outages or exact price paths inside a candle.",
               "'Earlier 70%' and 'latest 30%' check consistency across market regimes.",
               "Buy-and-hold includes modeled entry/exit fees and slippage, but remains fully invested while each strategy risks only a small slice per trade."]}
    if meta:
        t0, t1 = meta["trade_from"], meta["end"]
        split = int(t0 + 0.7 * (t1 - t0))
        res["window"] = {"from": fmt_ts(t0), "to": fmt_ts(t1), "split": fmt_ts(split)}
        res["benchmark"] = {"all": _buy_hold(meta["data"], t0, t1, cfg), "early": _buy_hold(meta["data"], t0, split, cfg),
                            "late": _buy_hold(meta["data"], split, t1, cfg)}
        for name in STRATEGIES:
            mine = [t for t in trades if t["strategy"] == name]
            sets = {"all": mine, "early": [t for t in mine if t["entry_ts"] < split],
                    "late": [t for t in mine if t["entry_ts"] >= split]}
            curve_points = meta["equity_curves"][name]
            curve_sets = {
                "all": [value for _, value in curve_points],
                "early": [value for ts, value in curve_points if ts < split],
                "late": [value for ts, value in curve_points if ts >= split],
            }
            sts = {
                k: compute_stats(pd.DataFrame(v), cfg.start_equity, mark_to_market_curve=curve_sets[k])
                for k, v in sets.items()
            }
            res["strategies"][name] = {k: _clean(v) for k, v in sts.items()}
            # Plot the same candle-by-candle liquidation equity used for max drawdown,
            # rather than a realized-only curve that hides open-position losses.
            res["strategies"][name]["curve"] = [float(value) for _, value in curve_points]
            res["strategies"][name]["trades"] = sorted(mine, key=lambda x: x["exit_ts"], reverse=True)[:100]
        # Stress-test identical signals/history with harsher execution costs.
        res["cost_stress"] = _cost_stress(cfg, frames)
        res["walk_forward"] = _walk_forward(cfg, frames)
    Path(cfg.backtest_path).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg.backtest_path).write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


# --------------------------------------------------------------------------- #
# Statistics and dashboard
# --------------------------------------------------------------------------- #
def compute_stats(df: pd.DataFrame, start_equity: float, mark_to_market_curve: list[float] | None = None) -> dict:
    n = len(df)
    if n == 0:
        dd_curve = np.asarray(mark_to_market_curve, dtype=float) if mark_to_market_curve else np.asarray([start_equity])
        peak = np.maximum.accumulate(dd_curve)
        max_dd = float(((dd_curve - peak) / peak).min()) if len(dd_curve) else 0.0
        return {"trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "profit_factor": 0.0,
                "expectancy_r": 0.0, "total_pnl": 0.0, "return_pct": 0.0, "max_dd": max_dd,
                "avg_win": 0.0, "avg_loss": 0.0, "curve": [start_equity]}
    df = df.sort_values("exit_ts")
    wins, losses = df[df["pnl"] > 0], df[df["pnl"] <= 0]
    gross_win, gross_loss = wins["pnl"].sum(), -losses["pnl"].sum()
    pf = gross_win / gross_loss if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)
    curve = np.concatenate([[start_equity], start_equity + df["pnl"].cumsum().to_numpy()])
    # Use candle-by-candle liquidation equity when supplied; otherwise fall back
    # to the realized closed-trade curve for standalone callers/tests.
    dd_curve = np.asarray(mark_to_market_curve, dtype=float) if mark_to_market_curve else curve
    peak = np.maximum.accumulate(dd_curve)
    return {
        "trades": n, "wins": len(wins), "losses": len(losses), "win_rate": len(wins) / n,
        "profit_factor": pf, "expectancy_r": float(df["r_multiple"].mean()),
        "total_pnl": float(df["pnl"].sum()), "return_pct": float(df["pnl"].sum() / start_equity),
        "max_dd": float(((dd_curve - peak) / peak).min()),
        "avg_win": float(wins["pnl"].mean()) if len(wins) else 0.0,
        "avg_loss": float(losses["pnl"].mean()) if len(losses) else 0.0,
        "curve": curve.tolist(),
    }


def readiness(st: dict, cfg: Config) -> list[tuple[str, bool]]:
    return [
        (f"At least {cfg.min_trades_ready} closed trades ({st['trades']} so far)", st["trades"] >= cfg.min_trades_ready),
        ("Positive expectancy after fees and slippage", st["trades"] > 0 and st["expectancy_r"] > 0),
        ("Profit factor of 1.3 or better", st["profit_factor"] >= 1.3),
        ("Max drawdown shallower than 15%", st["trades"] > 0 and st["max_dd"] > -0.15),
    ]


_COLORS = {
    "regime_switch": "#14b8a6", "short_pullback": "#ef4444", "breakout": "#f59e0b",
    "trend": "#10b981", "short_breakdown": "#8b5cf6", "pullback": "#3b82f6",
}
_STATUS = {"WAITING": ("Waiting", "wait"), "SIGNAL": ("Trade taken", "ok"),
           "IN_TRADE": ("In a trade", "info"), "SKIPPED": ("Signal skipped", "warn")}
esc = html.escape


def _nice(name: str) -> str:
    return name.replace('_', ' ')


CSS = """
:root{--bg:#f6f7fb;--card:#fff;--fg:#0f172a;--mut:#64748b;--line:#e2e8f0;--ok:#059669;--bad:#dc2626;
--warn:#d97706;--info:#2563eb;--soft:#f1f5f9}
@media(prefers-color-scheme:dark){:root{--bg:#0b1020;--card:#131a2e;--fg:#e6e9f2;--mut:#8b97b1;--line:#232c47;
--ok:#34d399;--bad:#f87171;--warn:#fbbf24;--info:#60a5fa;--soft:#1a2340}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1000px;margin:auto;padding:20px 16px 48px}
h1{font-size:24px;margin:0}h2{font-size:17px;margin:32px 0 4px}.sub{color:var(--mut);font-size:13px;margin:0 0 12px}
.top{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;justify-content:space-between}
.meta{color:var(--mut);font-size:13px;margin:6px 0 0}
.pill{display:inline-flex;gap:6px;align-items:center;padding:4px 12px;border-radius:99px;font-size:13px;font-weight:600;
background:var(--soft)}.pill:before{content:"";width:8px;height:8px;border-radius:50%;background:var(--ok)}
.pill.warn:before{background:var(--warn)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px}
.card h3{margin:0;font-size:16px;text-transform:capitalize}.card p{margin:0;color:var(--mut);font-size:13px}
.big{font-size:30px;font-weight:700;margin:10px 0 2px}.delta{font-size:14px;font-weight:600;margin-left:6px}
.up{color:var(--ok)}.down{color:var(--bad)}
.kv{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:12px 0}
.kv div{background:var(--soft);border-radius:10px;padding:8px}.kv b{display:block;font-size:16px}
.kv span{color:var(--mut);font-size:12px}
.bar{height:8px;background:var(--soft);border-radius:9px;overflow:hidden}.bar i{display:block;height:100%;background:var(--info)}
.hint{color:var(--mut);font-size:12px;margin-top:6px}
.chart{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px}
.chart svg{width:100%;height:auto}.grid{stroke:var(--line);stroke-width:1}.axis{fill:var(--mut);font-size:11px}
.base{stroke:var(--mut);stroke-dasharray:4 4;opacity:.5}.legend{color:var(--mut);font-size:13px;padding:0 6px}
.empty{color:var(--mut);padding:28px 8px;text-align:center}
.wrap{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:14px}
table{border-collapse:collapse;width:100%;font-size:14px}
th{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--mut);text-align:left;padding:10px 12px}
td{padding:10px 12px;border-top:1px solid var(--line);vertical-align:top}
.chip{display:inline-block;padding:2px 10px;border-radius:99px;font-size:12px;font-weight:600;background:var(--soft)}
.chip.ok{color:var(--ok)}.chip.warn{color:var(--warn)}.chip.info{color:var(--info)}.chip.wait{color:var(--mut)}
.chip.bad{color:var(--bad)}
details summary{cursor:pointer;list-style:none}details summary::-webkit-details-marker{display:none}
details summary small{display:block;color:var(--mut);font-size:12px;margin-top:2px;max-width:300px;white-space:normal}
details ul{list-style:none;margin:8px 0 0;padding:8px 10px;background:var(--soft);border-radius:10px;font-size:13px}
details li{padding:2px 0}details li.y span{color:var(--ok)}details li.n span{color:var(--bad)}
details li em{display:block;color:var(--mut);font-style:normal;font-size:12px;margin-left:18px}
.log{list-style:none;margin:0;padding:0;background:var(--card);border:1px solid var(--line);border-radius:14px}
.log li{display:flex;gap:12px;padding:9px 14px;border-top:1px solid var(--line);font-size:13px}
.log li:first-child{border-top:0}.log time{color:var(--mut);min-width:96px}
.coin{font-weight:600}.banner{background:var(--soft);border-left:4px solid var(--warn);border-radius:8px;padding:10px 14px;font-size:13px;margin:10px 0}
.notes{color:var(--mut);font-size:13px}.scan details{border-top:1px solid var(--line);padding:6px 0}.scan .sh{display:flex;justify-content:space-between;margin-bottom:6px}.mut{color:var(--mut)}
main{max-width:1440px;padding:26px 24px 60px}h1{font-size:28px;letter-spacing:-.03em}
.nav-tabs{display:flex;gap:8px;flex-wrap:wrap;margin:24px 0 18px;padding:8px;background:var(--card);border:1px solid var(--line);border-radius:14px;position:sticky;top:8px;z-index:5}
.nav-tabs button,.filter-row button{border:0;background:transparent;color:var(--mut);padding:9px 14px;border-radius:9px;font:600 13px system-ui;cursor:pointer}
.nav-tabs button.active{background:#263454;color:#fff}.tab-panel{display:none}.tab-panel.active{display:block}
.analysis-toolbar,.filter-row{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:12px 0}
.analysis-toolbar select,.filter-row input,.filter-row select{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:9px;padding:9px 12px}
.market-panel{display:none}.market-panel.active{display:block}
.analysis-grid{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(320px,1fr);gap:14px;align-items:start}
.market-chart,.decision-side{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px;min-width:0}
.chart-title{font-size:15px;font-weight:700;margin-bottom:10px}.market-chart svg{width:100%;height:auto}
.chart-legend{display:flex;gap:12px;flex-wrap:wrap;color:var(--mut);font-size:11px;padding:6px 4px}
.decision-card{border:1px solid var(--line);border-radius:11px;padding:12px;margin:10px 0;background:var(--bg)}
.decision-head{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.decision-card p{color:var(--mut);font-size:12px;margin:7px 0}.decision-progress{font-size:11px;color:var(--mut);margin:8px 0 5px}
.condition-row{display:grid;grid-template-columns:20px minmax(100px,1fr);gap:3px 8px;padding:7px 0;border-top:1px solid var(--line);font-size:12px}
.condition-mark{font-weight:800}.condition-mark.pass{color:var(--ok)}.condition-mark.fail{color:var(--bad)}
.condition-row small{grid-column:2;color:var(--mut);font-size:11px}
.first-blocker{font-size:11px;color:var(--warn);padding:8px;background:var(--soft);border-radius:7px;margin-top:8px}
.chart-empty{padding:60px 16px;text-align:center;color:var(--mut)}
.filter-row{justify-content:space-between}.filter-row input{min-width:220px;flex:1;max-width:360px}
.filter-hidden{display:none!important}
@media(max-width:900px){.analysis-grid{grid-template-columns:1fr}main{padding:16px 10px 40px}.nav-tabs{position:static}}

"""

JS = """
document.querySelectorAll('time[data-ts]').forEach(function(e){var d=new Date(+e.dataset.ts);
e.title=e.textContent;e.textContent=d.toLocaleString([],{day:'numeric',month:'short',hour:'2-digit',minute:'2-digit'})});
var p=document.getElementById('pill');if(p){var age=Date.now()-(+p.dataset.last),m=Math.round(age/60000);
if(age>(+p.dataset.max)){p.className='pill warn';p.textContent='No scan for '+(m>=120?Math.round(m/60)+' hours':m+' min')+' - check the bot'}}

document.querySelectorAll('[data-tab]').forEach(function(btn){btn.addEventListener('click',function(){
 document.querySelectorAll('[data-tab]').forEach(function(b){b.classList.toggle('active',b===btn)});
 document.querySelectorAll('.tab-panel').forEach(function(p){p.classList.toggle('active',p.id===btn.dataset.tab)});
})});
var marketSelect=document.getElementById('market-select');
function showMarket(){if(!marketSelect)return;document.querySelectorAll('.market-panel').forEach(function(p){p.classList.toggle('active',p.dataset.symbol===marketSelect.value)})}
if(marketSelect){marketSelect.addEventListener('change',showMarket);showMarket()}
document.querySelectorAll('[data-table-filter]').forEach(function(input){input.addEventListener('input',function(){
 var table=document.getElementById(input.dataset.tableFilter);if(!table)return;var q=input.value.toLowerCase();
 table.querySelectorAll('tbody tr').forEach(function(row){row.classList.toggle('filter-hidden',!row.textContent.toLowerCase().includes(q))})})});
document.querySelectorAll('[data-status-filter]').forEach(function(select){select.addEventListener('change',function(){
 var table=document.getElementById(select.dataset.statusFilter);if(!table)return;
 table.querySelectorAll('tbody tr').forEach(function(row){row.classList.toggle('filter-hidden',select.value!=='ALL'&&!row.textContent.toUpperCase().includes(select.value))})})});
"""


def _t(ms) -> str:
    return f'<time data-ts="{int(ms)}">{fmt_ts(ms)} UTC</time>' if ms else "-"


def _svg_curves(curves: dict, start: float) -> str:
    if all(len(c) < 2 for c in curves.values()):
        return (f'<div class="empty">The equity curve appears after the first trade closes. '
                f'Each strategy starts with {start:,.0f}.</div>')
    w, h, left, bot, top = 720, 230, 56, 24, 12
    vals = [v for c in curves.values() for v in c]
    lo, hi = min(vals + [start]), max(vals + [start])
    pad = (hi - lo) * 0.1 or hi * 0.01
    lo, hi = lo - pad, hi + pad
    n = max(len(c) for c in curves.values())
    X = lambda k: left + (w - left - 8) * k / max(n - 1, 1)
    Y = lambda v: top + (h - top - bot) * (1 - (v - lo) / (hi - lo))
    grid = "".join(
        f'<line x1="{left}" x2="{w - 8}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="grid"/>'
        f'<text x="{left - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" class="axis">{v:,.0f}</text>'
        for v in np.linspace(lo, hi, 5))
    base = f'<line x1="{left}" x2="{w - 8}" y1="{Y(start):.1f}" y2="{Y(start):.1f}" class="base"/>'
    lines = "".join(
        f'<polyline fill="none" stroke="{_COLORS.get(k, "#888")}" stroke-width="2.5" stroke-linejoin="round" '
        f'points="{" ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(c))}"/>'
        for k, c in curves.items())
    legend = " &nbsp; ".join(f'<span style="color:{_COLORS.get(k, "#888")}">&#9679;</span> {_nice(k)}' for k in curves)
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Equity curves">{grid}{base}{lines}</svg>'
            f'<div class="legend">{legend} &nbsp; <span class="mut">x-axis: candle timestamps (spacing is index-based), dashed line: starting balance</span></div>')


def _scan_row(name, r) -> str:
    label, cls = _STATUS.get(r["status"], (r["status"], "wait"))
    checks = json.loads(r["checks"])
    miss = next((c for c in checks if not c[1]), None)
    why = {"SIGNAL": "All conditions met", "IN_TRADE": "Managing an open trade",
           "SKIPPED": "Signal found, but no trade opened"}.get(r["status"]) \
        or (f"Missing: {miss[0]}" if miss else "")
    items = "".join(
        f"<li class='{'y' if ok else 'n'}'><span>{'&#10003;' if ok else '&#10007;'}</span> {esc(lbl)}<em>{esc(det)}</em></li>"
        for lbl, ok, det in checks)
    return (f"<details><summary><span class='chip {cls}'>{label}</span> <b>{_nice(name)}</b> "
            f"<span class='mut'>{r['passed']}/{r['total']}</span><small>{esc(why)}</small></summary><ul>{items}</ul></details>")



def _market_chart_html(con: sqlite3.Connection, cfg: Config, symbol: str) -> str:
    rows = list(reversed(con.execute(
        """SELECT * FROM market_candles WHERE symbol=? AND timeframe=?
           ORDER BY ts DESC LIMIT 90""", (symbol, cfg.timeframe)
    ).fetchall()))
    if len(rows) < 2:
        return "<div class='chart-empty'>Chart history is building. Completed scans will populate this chart.</div>"
    w,h,left,right,top,bottom=920,330,58,14,18,36
    lo=min(float(r["low"]) for r in rows); hi=max(float(r["high"]) for r in rows)
    pad=max((hi-lo)*.08,abs(hi)*.001); lo-=pad; hi+=pad
    x=lambda i:left+i*(w-left-right)/max(1,len(rows)-1)
    y=lambda p:top+(hi-p)*(h-top-bottom)/(hi-lo)
    grid="".join(f'<line x1="{left}" x2="{w-right}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>'
                 f'<text x="{left-7}" y="{y(v)+4:.1f}" text-anchor="end" class="axis">{v:.5g}</text>'
                 for v in np.linspace(lo,hi,5))
    sticks=[]
    for i,r in enumerate(rows):
        xx=x(i); yo=y(float(r["open"])); yc=y(float(r["close"]))
        color="#22c55e" if r["close"]>=r["open"] else "#ef4444"
        sticks.append(f'<line x1="{xx:.1f}" x2="{xx:.1f}" y1="{y(float(r["high"])):.1f}" y2="{y(float(r["low"])):.1f}" stroke="{color}"/>'
                      f'<rect x="{xx-2.7:.1f}" y="{min(yo,yc):.1f}" width="5.4" height="{max(1.5,abs(yc-yo)):.1f}" fill="{color}"/>')
    def line(field,color):
        pts=" ".join(f'{x(i):.1f},{y(float(r[field])):.1f}' for i,r in enumerate(rows) if r[field] is not None)
        return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/>'
    last=rows[-1]; cy=y(float(last["close"]))
    svg=(f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(symbol)} candlestick chart">{grid}'
         f'{"".join(sticks)}{line("ema50","#f59e0b")}{line("ema200","#a78bfa")}'
         f'<line x1="{left}" x2="{w-right}" y1="{cy:.1f}" y2="{cy:.1f}" stroke="#60a5fa" stroke-dasharray="5 4"/>'
         f'<circle cx="{x(len(rows)-1):.1f}" cy="{cy:.1f}" r="4" fill="#60a5fa"/>'
         f'<text x="{w-right-4}" y="{max(13,cy-7):.1f}" text-anchor="end" class="axis">{float(last["close"]):.6g}</text>'
         f'<text x="{left}" y="{h-8}" class="axis">{esc(fmt_ts(rows[0]["ts"]))} UTC</text>'
         f'<text x="{w-right}" y="{h-8}" text-anchor="end" class="axis">{esc(fmt_ts(last["ts"]))} UTC</text></svg>')
    return svg+"<div class='chart-legend'><span style='color:#22c55e'>● Up candle</span> <span style='color:#ef4444'>● Down candle</span> <span style='color:#f59e0b'>━ EMA 50</span> <span style='color:#a78bfa'>━ EMA 200</span> <span style='color:#60a5fa'>┄ Latest close</span></div>"


def _decision_center_html(con: sqlite3.Connection, cfg: Config, scans: dict) -> str:
    panels=[]
    for symbol in cfg.symbols:
        cards=[]
        for name in active_strategy_names(cfg):
            r=scans.get((name,symbol))
            if not r: continue
            checks=json.loads(r["checks"] or "[]")
            failed=[c for c in checks if not c[1]]
            status=r["status"]
            if status=="IN_TRADE": headline,tone,reason="Position already open","info","The bot is managing this position; it will not stack another entry for this strategy and coin."
            elif status=="SIGNAL": headline,tone,reason="Entry opened","ok","All technical conditions passed and a next-candle entry was recorded."
            elif status=="SKIPPED": headline,tone,reason="Signal found, entry rejected","warn","Technical setup passed, but portfolio/risk controls rejected the entry. See Activity for the exact reason."
            elif status=="WAITING_NEXT_OPEN": headline,tone,reason="Waiting for next candle","warn","Setup passed, but the next candle open was unavailable. The engine will not invent a fill price."
            elif failed: headline,tone,reason="No entry — conditions not met","bad",f"{len(failed)} of {len(checks)} required conditions are still failing."
            else: headline,tone,reason="Waiting for confirmation","wait","No complete entry signal was recorded on this candle."
            checks_html="".join(
                f"<div class='condition-row'><span class='condition-mark {'pass' if ok else 'fail'}'>{'✓' if ok else '×'}</span><span>{esc(label)}</span><small>{esc(detail)}</small></div>"
                for label,ok,detail in checks)
            blocker=f"First blocker: {esc(failed[0][0])} — {esc(failed[0][2])}" if failed else "No failed technical filters."
            cards.append(f"<article class='decision-card'><div class='decision-head'><b>{_nice(name)}</b><span class='chip {tone}'>{esc(headline)}</span></div>"
                         f"<p>{esc(reason)}</p><div class='decision-progress'>{r['passed']}/{r['total']} conditions passed</div>"
                         f"<div class='condition-list'>{checks_html}</div><div class='first-blocker'>{blocker}</div></article>")
        latest=max((r["ts"] for (n,s),r in scans.items() if s==symbol),default=None)
        panels.append(f"<section class='market-panel' data-symbol='{esc(symbol)}'><div class='analysis-grid'>"
                      f"<div class='market-chart'><div class='chart-title'>{esc(symbol)} · {esc(cfg.timeframe)} candles</div>{_market_chart_html(con,cfg,symbol)}</div>"
                      f"<aside class='decision-side'><div class='chart-title'>Strategy decisions</div><p class='sub'>Latest closed candle · {_t(latest)}</p>"
                      f"{''.join(cards) or '<div class=empty>No scans yet.</div>'}</aside></div></section>")
    opts="".join(f"<option value='{esc(s)}'>{esc(s)}</option>" for s in cfg.symbols)
    return f"<div class='analysis-toolbar'><label>Market <select id='market-select'>{opts}</select></label><span class='mut'>Choose a coin to inspect its candles and every strategy decision.</span></div><div id='market-panels'>{''.join(panels)}</div>"


def _f(x) -> float:
    return float("inf") if x == "inf" else float(x)


def _backtest_html(cfg: Config, bt: dict | None) -> str:
    if not bt or not bt.get("strategies"):
        return ("<h2>Historical backtest</h2><div class='banner'>No backtest yet. On the server run "
                "<code>python paper_trader.py backtest</code> to test the strategies on past candles.</div>")
    sc, bench = bt["start_equity"], bt["benchmark"]
    weak = [k for k, v in bt["coverage"].items() if v.get("complete", 0) < 0.8]
    warn = (f"<div class='banner'>History looks incomplete for {esc(', '.join(weak))} (under 80% of the expected candles). "
            "Treat these results with caution.</div>") if weak else ""
    rows = []
    for name, v in bt["strategies"].items():
        a, e, l = v["all"], v["early"], v["late"]
        checks = [("30+ trades", a["trades"] >= cfg.min_trades_ready),
                  ("positive expectancy", a["trades"] > 0 and a["expectancy_r"] > 0),
                  ("profit factor 1.3+", _f(a["profit_factor"]) >= 1.3),
                  ("drawdown under 15%", a["trades"] > 0 and a["max_dd"] > -0.15),
                  ("positive in both periods", e["trades"] > 0 and l["trades"] > 0 and e["expectancy_r"] > 0 and l["expectancy_r"] > 0)]
        failed = [t for t, ok in checks if not ok]
        cls, label = ("ok", "Passes all 5") if not failed else (("warn", f"Mixed ({5 - len(failed)}/5)") if len(failed) <= 2 else ("bad", f"Not working ({5 - len(failed)}/5)"))
        pf = "inf" if a["profit_factor"] == "inf" else f"{_f(a['profit_factor']):.2f}"
        rr = lambda st: f"{st['return_pct']:+.1%} <span class='mut'>({st['trades']})</span>"
        rows.append(f"<tr><td class='coin'>{_nice(name)}</td><td>{a['trades']}</td><td>{a['win_rate']:.0%}</td><td>{pf}</td>"
                    f"<td class='{'up' if a['total_pnl'] > 0 else 'down'}'>{a['return_pct']:+.1%}</td><td>{a['max_dd']:.1%}</td>"
                    f"<td>{rr(e)}</td><td>{rr(l)}</td><td><span class='chip {cls}'>{label}</span>"
                    f"<div class='mut' style='font-size:12px'>{'Missing: ' + ', '.join(failed) if failed else ''}</div></td></tr>")
    rows.append(f"<tr><td class='coin'>Buy &amp; hold</td><td>-</td><td>-</td><td>-</td><td>{bench['all']:+.1%}</td><td>-</td>"
                f"<td>{bench['early']:+.1%}</td><td>{bench['late']:+.1%}</td><td class='mut'>Same coins, no trading</td></tr>")
    tbl = ("<div class='wrap'><table><tr><th>Strategy</th><th>Trades</th><th>Win rate</th><th>Profit factor</th><th>Return</th>"
           "<th>Max drawdown</th><th>Earlier 70% (trades)</th><th>Latest 30% (trades)</th><th>Verdict</th></tr>" + "".join(rows) + "</table></div>")
    cov = "".join(f"<tr><td>{esc(k)}</td><td>{v['candles']}</td><td>{v['complete']:.0%}</td><td>{esc(v['from'])}</td><td>{esc(v['to'])}</td>"
                  f"<td>{esc(v.get('error', ''))}</td></tr>" for k, v in bt["coverage"].items())
    trs = sorted((dict(t, strategy=n) for n, v in bt["strategies"].items() for t in v["trades"]), key=lambda x: x["exit_ts"], reverse=True)[:100]
    trows = "".join(f"<tr><td>{_nice(t['strategy'])}</td><td class='coin'>{esc(t['symbol'])}</td><td>{_t(t['entry_ts'])}</td><td>{_t(t['exit_ts'])}</td>"
                    f"<td>{t['exit_reason']}</td><td class='{'up' if t['pnl'] > 0 else 'down'}'>{t['pnl']:+.2f}</td><td>{t['r_multiple']:+.2f}R</td></tr>" for t in trs)
    stress_html = ""
    stress = bt.get("cost_stress", {})
    if stress:
        stress_rows = []
        for name, values in bt["strategies"].items():
            cells = [f"<td class='coin'>{_nice(name)}</td>",
                     f"<td>{values['all']['return_pct']:+.1%}</td>"]
            for scenario in ("1.5x_costs", "2x_costs"):
                st = stress.get(scenario, {}).get("strategies", {}).get(name)
                if st:
                    pf = "inf" if st["profit_factor"] == "inf" else f"{st['profit_factor']:.2f}"
                    cells.append(f"<td>{st['return_pct']:+.1%}</td><td>{pf}</td><td>{st['max_dd']:.1%}</td>")
                else:
                    cells.extend(["<td>-</td>", "<td>-</td>", "<td>-</td>"])
            stress_rows.append("<tr>" + "".join(cells) + "</tr>")
        stress_html = (
            "<h3>Execution-cost stress test</h3><p class='sub'>Same candles and signals, with fees and slippage multiplied. "
            "This is a sensitivity check, not a forecast.</p><div class='wrap'><table>"
            "<tr><th rowspan='2'>Strategy</th><th rowspan='2'>Baseline return</th>"
            "<th colspan='3'>1.5x costs</th><th colspan='3'>2x costs</th></tr>"
            "<tr><th>Return</th><th>PF</th><th>Max DD</th><th>Return</th><th>PF</th><th>Max DD</th></tr>"
            + "".join(stress_rows) + "</table></div>"
        )
    walk_html = ""
    wf = bt.get("walk_forward", {})
    wf_folds = wf.get("folds", [])
    if wf_folds:
        wf_rows = []
        for index, fold in enumerate(wf_folds, 1):
            for name, st in fold.get("strategies", {}).items():
                pf = "inf" if st["profit_factor"] == "inf" else f"{st['profit_factor']:.2f}"
                wf_rows.append(
                    f"<tr><td>{index}</td><td>{esc(fold['from'])} – {esc(fold['to'])}</td>"
                    f"<td class='coin'>{_nice(name)}</td><td>{st['trades']}</td>"
                    f"<td class='{'up' if st['return_pct'] > 0 else 'down'}'>{st['return_pct']:+.1%}</td>"
                    f"<td>{pf}</td><td>{st['max_dd']:.1%}</td><td>{st['expectancy_r']:+.3f}R</td></tr>"
                )
        walk_html = (
            f"<h3>Chronological walk-forward check ({wf.get('fold_days', 90)}-day windows)</h3>"
            "<p class='sub'>Fixed strategy rules are evaluated in successive time windows. Each window uses earlier candles only for indicator warmup. "
            "Rules are not trained or tuned in this procedure; this is a consistency check, not a guarantee.</p>"
            "<div class='wrap'><table><tr><th>Fold</th><th>Evaluation window (UTC)</th><th>Strategy</th><th>Trades</th>"
            "<th>Net return</th><th>PF</th><th>Max DD</th><th>Expectancy</th></tr>"
            + "".join(wf_rows) + "</table></div>"
        )
    else:
        walk_html = "<h3>Chronological walk-forward check</h3><p class='sub'>Not enough historical data to form evaluation windows.</p>"
    curves = {n: v["curve"] for n, v in bt["strategies"].items()}
    w = bt.get("window", {})
    return f"""<h2>Historical backtest</h2>
<p class="sub">{esc(bt['exchange'])} &middot; {esc(bt['timeframe'])} &middot; {esc(w.get('from', '-'))} to {esc(w.get('to', '-'))} UTC &middot;
fees {bt['fee']:.2%} + slippage {bt['slippage']:.2%} per side &middot; run {_t(bt['generated_at'])}. Each strategy has one {sc:,.0f} account shared across all coins.</p>
{warn}{tbl}{stress_html}{walk_html}<div class="chart" style="margin-top:12px">{_svg_curves(curves, sc)}</div>
<details style="margin-top:10px"><summary class="hint">Data coverage by coin</summary><div class="wrap"><table><tr><th>Coin</th><th>Candles</th><th>Complete</th><th>From</th><th>To</th><th>Error</th></tr>{cov}</table></div></details>
<details><summary class="hint">Latest 100 backtest trades</summary><div class="wrap"><table><tr><th>Strategy</th><th>Coin</th><th>Entered</th><th>Exited</th><th>How it ended</th><th>P&amp;L</th><th>R</th></tr>{trows or "<tr><td colspan='7'>None</td></tr>"}</table></div></details>
<details><summary class="hint">Assumptions and limits</summary><ul class="notes">{"".join(f"<li>{esc(n)}</li>" for n in bt['notes'])}</ul></details>"""


def write_report(cfg: Config, con: sqlite3.Connection) -> None:
    tf = TF_MS[cfg.timeframe]
    trades = pd.read_sql_query("SELECT * FROM trades ORDER BY id", con)
    closed, opened = trades[trades["status"] == "CLOSED"], trades[trades["status"] == "OPEN"]
    scans = {(r["strategy"], r["symbol"]): r for r in con.execute("SELECT * FROM scans")}
    events = con.execute("SELECT * FROM events ORDER BY id DESC LIMIT 25").fetchall()
    prices = {sym: r["price"] for (_, sym), r in scans.items()}
    last_scan = max((r["ts"] for r in scans.values()), default=None)
    stats = {n: compute_stats(closed[closed["strategy"] == n], cfg.start_equity) for n in STRATEGIES}

    cards = []
    for n, st in stats.items():
        pf = "-" if st["trades"] == 0 else ("inf" if st["profit_factor"] == float("inf") else f"{st['profit_factor']:.2f}")
        eq = cfg.start_equity + st["total_pnl"]
        cls = "up" if st["total_pnl"] > 0 else "down" if st["total_pnl"] < 0 else "mut"
        prog = min(100, 100 * st["trades"] / cfg.min_trades_ready)
        checks = "".join(f"<li class='{'y' if ok else 'n'}'><span>{'&#10003;' if ok else '&#10007;'}</span> {esc(t)}</li>"
                         for t, ok in readiness(st, cfg))
        cards.append(f"""<article class="card"><h3>{_nice(n)}</h3><p>{INFO[n]}</p>
<div class="big">{eq:,.2f}<span class="delta {cls}">{st['return_pct']:+.2%}</span></div>
<div class="kv"><div><b>{st['trades']}</b><span>closed trades</span></div>
<div><b>{st['win_rate']:.0%}</b><span>win rate ({st['wins']}W/{st['losses']}L)</span></div>
<div><b>{pf}</b><span>profit factor</span></div>
<div><b>{st['expectancy_r']:+.2f}R</b><span>avg per trade</span></div>
<div><b>{st['max_dd']:.1%}</b><span>max drawdown</span></div>
<div><b>{st['total_pnl']:+,.2f}</b><span>total P&amp;L</span></div></div>
<div class="bar"><i style="width:{prog:.0f}%"></i></div>
<div class="hint">{st['trades']} of {cfg.min_trades_ready} trades needed before the results mean much</div>
<details><summary class="hint">Ready for real money? (not yet unless all four are ticked)</summary>
<ul>{checks}</ul></details></article>""")

    ups = downs = 0
    scan_cards = []
    for sym in cfg.symbols:
        r0 = scans.get(("pullback", sym))
        if r0:
            c0 = json.loads(r0["checks"])[0]
            if c0[0].startswith("Uptrend"):
                ups += 1 if c0[1] else 0
                downs += 0 if c0[1] else 1
        body = "".join(_scan_row(n, scans[(n, sym)]) for n in STRATEGIES if (n, sym) in scans) \
            or "<span class='mut'>waiting for first scan</span>"
        px = f"{prices[sym]:.6g}" if sym in prices else "-"
        scan_cards.append(f"<div class='card scan'><div class='sh'><span class='coin'>{esc(sym)}</span>"
                          f"<span class='mut'>{px}</span></div>{body}</div>")
    regime = ""
    if ups + downs:
        why = " Long strategies require rising uptrends; short & adaptive strategies remain active." if ups == 0 else \
              (" Short strategies wait for falling downtrends." if downs == 0 else "")
        regime = (f"<div class='banner'><b>Market right now:</b> {ups} of {ups + downs} coins are in a rising uptrend "
                  f"and {downs} are in a downtrend/chop.{why}</div>")
    scanner = regime + f"<div class='cards'>{''.join(scan_cards)}</div>"

    orows = []
    for r in opened.itertuples():
        now = prices.get(r.symbol)
        short = r.side == "SHORT"
        chg = None if not now else ((r.entry_price - now) if short else (now - r.entry_price)) / r.entry_price
        pl = "-" if chg is None else f"<span class='{'up' if chg >= 0 else 'down'}'>{chg:+.2%}</span>"
        cur_stop_val = getattr(r, "cur_stop", None)
        cur_stop_val = float(cur_stop_val) if cur_stop_val is not None else float(r.stop)
        init_stop_val = float(r.stop)
        if abs(cur_stop_val - init_stop_val) < 1e-6:
            stop_display = f"{cur_stop_val:.6g}"
        else:
            stop_display = f"<b>{cur_stop_val:.6g}</b> <small class='mut'>(orig {init_stop_val:.6g})</small>"
        desk_badge = ""
        try:
            dv = con.execute("SELECT final_action, sizing_multiplier FROM desk_sessions WHERE symbol=? ORDER BY timestamp DESC LIMIT 1", (r.symbol,)).fetchone()
            if dv:
                act, sz = dv[0], dv[1]
                chip_cls = "ok" if act == "EXECUTE" else ("warn" if act == "REDUCE" else "bad")
                desk_badge = f" <span class='chip {chip_cls}' style='font-size:10px;'>DESK: {act} ({sz:g}x)</span>"
        except Exception:
            pass
        orows.append(f"<tr><td>{_nice(r.strategy)}{desk_badge}</td><td class='coin'>{esc(r.symbol)}</td>"
                     f"<td><span class='chip {'bad' if short else 'ok'}'>{r.side}</span></td><td>{_t(r.entry_ts)}</td>"
                     f"<td>{r.entry_price:.6g}</td><td>{f'{now:.6g}' if now else '-'}</td><td>{pl}</td>"
                     f"<td class='down'>{stop_display}</td><td class='up'>{r.target:.6g}</td></tr>")
    open_tbl = ("<div class='wrap'><table><tr><th>Strategy</th><th>Coin</th><th>Side</th><th>Entered</th><th>Entry</th>"
                "<th>Now</th><th>Open P/L</th><th>Stop (active)</th><th>Target</th></tr>"
                + ("".join(orows) or "<tr><td colspan='9' class='mut'>No open trades right now.</td></tr>") + "</table></div>")

    crows = []
    for r in closed.sort_values("exit_ts", ascending=False).head(50).itertuples():
        win = r.outcome == "WIN"
        how = {"TARGET": "Hit target", "STOP": "Hit stop", "TIME": "Time limit"}.get(r.exit_reason, r.exit_reason)
        crows.append(f"<tr><td>{_nice(r.strategy)}</td><td class='coin'>{esc(r.symbol)}</td>"
                     f"<td><span class='chip {'bad' if r.side == 'SHORT' else 'ok'}'>{r.side}</span></td>"
                     f"<td>{_t(r.entry_ts)}</td><td>{_t(r.exit_ts)}</td><td>{how}</td>"
                     f"<td><span class='chip {'ok' if win else 'bad'}'>{r.outcome}</span></td>"
                     f"<td class='{'up' if win else 'down'}'>{r.pnl:+.2f}</td><td>{r.r_multiple:+.2f}R</td></tr>")
    closed_tbl = ("<div class='wrap'><table><tr><th>Strategy</th><th>Coin</th><th>Side</th><th>Entered</th><th>Exited</th>"
                  "<th>How it ended</th><th>Result</th><th>P&amp;L</th><th>R</th></tr>"
                  + ("".join(crows) or "<tr><td colspan='9' class='mut'>No closed trades yet. Wins and losses will be listed here.</td></tr>")
                  + "</table></div>")

    dot = {"open": "ok", "close": "info", "skip": "warn", "error": "bad", "scan": "wait"}
    log_html = "<ul class='log'>" + "".join(
        f"<li>{_t(e['ts'])}<span><span class='chip {dot.get(e['kind'], 'wait')}'>{e['kind']}</span> {esc(e['text'])}</span></li>"
        for e in events) + ("" if events else "<li class='mut'>Nothing yet.</li>") + "</ul>"

    bt = None
    try:
        bt = json.loads(Path(cfg.backtest_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    bh = []
    since = None
    for sym in cfg.symbols:
        m = con.execute("SELECT v FROM meta WHERE k=?", (f"bh:{sym}",)).fetchone()
        if m and sym in prices:
            m = json.loads(m["v"])
            bh.append(prices[sym] / m["price"] - 1)
            since = m["ts"] if since is None else min(since, m["ts"])
    bench_card = ""
    if bh:
        v = float(np.mean(bh))
        bench_card = (f"<article class='card'><h3>Buy &amp; hold</h3><p>Same coins, equal weight, no trading</p>"
                      f"<div class='big'><span class='{'up' if v >= 0 else 'down'}'>{v:+.2%}</span></div>"
                      f"<div class='hint'>Since {_t(since)}. The bot should beat this to be worth running. It is fully invested, "
                      "while the strategies only risk a small slice per trade, so compare roughly.</div></article>")
    bt_html = _backtest_html(cfg, bt)
    nxt = (last_scan // tf + 1) * tf + 15_000 if last_scan else None
    pill = (f'<span class="pill" id="pill" data-last="{last_scan}" data-max="{int(tf * 2.5)}">Live &middot; last scan {_t(last_scan)}</span>'
            if last_scan else '<span class="pill warn">Waiting for first scan</span>')
    top_nav = """<div class="top-nav" style="display:flex;justify-content:space-between;align-items:center;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px 18px;margin-bottom:20px;">
  <div style="font-weight:700;font-size:16px;display:flex;align-items:center;gap:10px;">
    <span>🏛️ Crypto Trading Platform</span>
    <span class="chip ok" style="font-size:11px;">Phase 3+4A Ready</span>
  </div>
  <div style="display:flex;gap:10px;">
    <a href="index.html" style="padding:7px 16px;border-radius:8px;background:var(--info);color:#fff;font-weight:600;font-size:13px;text-decoration:none;">Trading Journal</a>
    <a href="desk.html" style="padding:7px 16px;border-radius:8px;background:var(--soft);color:var(--mut);font-weight:600;font-size:13px;text-decoration:none;">🏛️ AI War Room</a>
  </div>
</div>"""

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="300">
<title>Paper trading journal</title><style>{CSS}</style></head><body><main>
{top_nav}
<div class="top"><div><h1>Paper trading journal</h1>
<p class="meta">Simulated money only &middot; {esc(cfg.exchange)} &middot; {esc(cfg.timeframe)} candles &middot;
{esc(', '.join(cfg.symbols))}</p></div>{pill}</div>
<p class="meta">Each strategy starts with {cfg.start_equity:,.0f}, risks {cfg.risk_pct:.0%} per trade, and caps same-side exposure at {cfg.max_same_side} trades. Fees
{cfg.fee:.2%} and slippage {cfg.slippage:.2%} per side are included. Next scan around {_t(nxt)}.</p>

<nav class="nav-tabs" aria-label="Dashboard sections"><button class="active" data-tab="overview">Overview</button><button data-tab="analysis">Live analysis</button><button data-tab="positions">Open trades</button><button data-tab="history">Trade history</button><button data-tab="research">Strategy lab</button><button data-tab="activity">Activity</button></nav>
<section class="tab-panel active" id="overview"><h2>Live paper trading</h2><p class="sub">Performance by strategy using closed paper trades.</p><div class="cards">{''.join(cards)}{bench_card}</div><h2>Equity curve</h2><p class="sub">Account value after each closed trade.</p><div class="chart">{_svg_curves({n: s['curve'] for n, s in stats.items()}, cfg.start_equity)}</div></section>
<section class="tab-panel" id="analysis"><h2>Live market analysis</h2><p class="sub">Candlestick history, EMA overlays, and plain-language reasons behind each strategy decision.</p>{_decision_center_html(con, cfg, scans)}<h2>Condition scanner</h2><p class="sub">Detailed condition checks for every coin and strategy.</p>{scanner}</section>
<section class="tab-panel" id="positions"><h2>Open trades</h2><p class="sub">Positions currently being managed by the paper engine.</p><div class="filter-row"><input data-table-filter="open-trades-table" placeholder="Search strategy or coin…"><select data-status-filter="open-trades-table"><option value="ALL">All sides</option><option value="LONG">Long</option><option value="SHORT">Short</option></select></div><div id="open-trades-table">{open_tbl}</div></section>
<section class="tab-panel" id="history"><h2>Closed trade history</h2><p class="sub">Search and filter completed positions.</p><div class="filter-row"><input data-table-filter="closed-trades-table" placeholder="Search closed trades…"><select data-status-filter="closed-trades-table"><option value="ALL">All results</option><option value="WIN">Wins</option><option value="LOSS">Losses</option></select></div><div id="closed-trades-table">{closed_tbl}</div></section>
<section class="tab-panel" id="research"><h2>Strategy lab</h2><p class="sub">Historical simulations, execution-cost stress tests and walk-forward checks. These are not live results.</p>{bt_html}</section>
<section class="tab-panel" id="activity"><h2>Activity &amp; system events</h2><p class="sub">Recent scans, entries, exits, skips and errors.</p>{log_html}</section>
<p class="meta" style="margin-top:24px">Simulated results. Doing well on a small sample does not prove a strategy
will work with real money. Times are shown in your local time zone.</p>
</main><script>{JS}</script></body></html>"""
    Path(cfg.report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg.report_path).write_text(page, encoding="utf-8")

    try:
        from src.dashboard.desk_view import write_desk_report
        from src.ai_desk.orchestrator import flush_feed
        write_desk_report(cfg, con)
        flush_feed(con, cfg.desk_feed_path)
    except Exception as e:
        log.debug("AI Desk report sync skipped: %s", e)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def cycle(cfg: Config, ex) -> None:
    con = connect(cfg.db_path)
    try:
        process_telegram_updates(cfg, con, ex)
        s = run_once(cfg, con, ex)
        write_report(cfg, con)
        process_telegram_updates(cfg, con, ex)
        log.info("cycle done: opened=%(opened)d closed=%(closed)d errors=%(errors)d", s)
    finally:
        con.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Crypto paper-trading forward tester")
    ap.add_argument("command", choices=["run", "loop", "report", "backtest", "telegram", "boss_review"])
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = Config()

    if args.command == "report":
        con = connect(cfg.db_path)
        write_report(cfg, con)
        con.close()
        return 0

    if args.command == "boss_review":
        con = connect(cfg.db_path)
        try:
            from src.ai_desk.client import GeminiDeskClient
            from src.ai_desk.agents.boss import generate_boss_review, format_boss_telegram_message
            from src.dashboard.desk_view import write_desk_report
            from src.ai_desk.orchestrator import flush_feed

            client = GeminiDeskClient(api_key=cfg.gemini_api_key)
            review, t_in, t_out = generate_boss_review(
                client=client,
                con=con,
                start_equity=cfg.start_equity,
                max_loss_pct=cfg.boss_max_weekly_loss_pct,
                model=cfg.model_boss,
            )
            msg = format_boss_telegram_message(review)
            print("\n" + "=" * 80)
            print(msg)
            print("=" * 80 + "\n")
            if cfg.telegram_token:
                send_telegram_message(cfg, msg)
                con.execute("UPDATE boss_reports SET telegram_sent=1 WHERE id=(SELECT MAX(id) FROM boss_reports)")
                con.commit()
            write_desk_report(cfg, con)
            flush_feed(con, cfg.desk_feed_path)
            return 0
        finally:
            con.close()

    ex = make_exchange(cfg)
    if args.command == "telegram":
        print("Starting Telegram command listener (Ctrl+C to stop)...")
        while True:
            con = connect(cfg.db_path)
            try:
                process_telegram_updates(cfg, con, ex)
            except Exception as e:
                log.warning("telegram poll error: %s", e)
            finally:
                con.close()
            time.sleep(2.0)
        return 0
    if args.command == "backtest":
        res = run_backtest(cfg, ex)
        con = connect(cfg.db_path)
        write_report(cfg, con)
        con.close()
        print(f"Saved {cfg.backtest_path}; dashboard updated: {cfg.report_path}")
        for name, v in res["strategies"].items():
            a = v["all"]
            print(f"{name:15s} trades={a['trades']:4d} win={a['win_rate']:.0%} PF={a['profit_factor']} "
                  f"return={a['return_pct']:+.1%} maxDD={a['max_dd']:.1%}")
        if res["benchmark"]:
            print(f"{'buy&hold':15s} return={res['benchmark']['all']:+.1%}")
        return 0
    if args.command == "run":
        cycle(cfg, ex)
        return 0

    step = TF_MS[cfg.timeframe]
    while True:
        try:
            cycle(cfg, ex)
        except Exception:
            log.exception("cycle failed; will retry next candle")
        wake = (now_ms() // step + 1) * step + 15_000
        while now_ms() < wake:
            token = cfg.telegram_token or os.getenv("TELEGRAM_TOKEN", "")
            if token:
                con = connect(cfg.db_path)
                try:
                    process_telegram_updates(cfg, con, ex)
                except Exception as e:
                    log.warning("telegram poll error: %s", e)
                finally:
                    con.close()
            time.sleep(min(3.0, max(0.5, (wake - now_ms()) / 1000)))


if __name__ == "__main__":
    sys.exit(main())