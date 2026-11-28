"""
scripts/dry_run_ai_desk.py
Local dry-run simulator for the Gemini AI Trading Desk & Live War Room.

Validates the full multi-agent deliberation cycle:
1. Candidate technical signal & market context ingestion
2. Manfred (Technical Setup Pitcher)
3. Kishore (Quantitative Risk Reviewer)
4. Jino (Macro / News Sentinel with Google Search Grounding)
5. Consensus resolution & sizing multiplier assignment
6. Counterfactual shadow trade tracking & exit evaluation
7. The Boss (Weekly circuit breaker & agent report card)
8. Generation and verification of docs/desk.html and docs/desk_feed.json
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import sys
import time
from pathlib import Path
from types import SimpleNamespace

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Add repo root to path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
from src.ai_desk.schemas import (
    CandidateSignal,
    MarketContext,
    CandleSummary,
    ManfredPitch,
    EntryPlan,
    KishoreReview,
    JinoVerdict,
    Citation,
    BossWeeklyReview,
    AgentGrade,
)
from src.ai_desk.shadow import init_ai_desk_db, record_shadow_trade, update_shadow_trades
from src.ai_desk.orchestrator import deliberate_candidate_signal, flush_feed
from src.dashboard.desk_view import write_desk_report
from src.ai_desk.agents import boss


def run_dry_run(use_live_api: bool = False) -> int:
    print("=" * 70)
    print("🚀 GEMINI AI TRADING DESK — LOCAL DRY-RUN SIMULATOR (PHASE 4A)")
    print("=" * 70)

    db_path = REPO_ROOT / "cache_data" / "dry_run_ai_desk.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    con = sqlite3.connect(str(db_path))
    init_ai_desk_db(con)

    con.execute("""
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT,
            strategy TEXT,
            side TEXT,
            entry_ts INTEGER,
            entry_price REAL,
            stop REAL,
            target REAL,
            shares REAL,
            pnl REAL,
            status TEXT,
            exit_ts INTEGER,
            exit_price REAL,
            exit_reason TEXT
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS market_candles (
            symbol TEXT,
            ts INTEGER,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume REAL
        )
    """)

    docs_dir = REPO_ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    desk_html_path = docs_dir / "desk.html"
    desk_feed_path = docs_dir / "desk_feed.json"

    cfg = SimpleNamespace(
        ai_desk_enabled=True,
        ai_desk_mode="shadow",
        ai_fail_open=True,
        start_equity=1000.0,
        boss_max_weekly_loss_pct=0.05,
        fee=0.0005,
        slippage=0.0010,
        desk_report_path=str(desk_html_path),
        desk_feed_path=str(desk_feed_path),
        model_manfred="gemini-3.5-flash-lite",
        model_kishore="gemini-3.5-flash-lite",
        model_jino="gemini-4-hydrogen",
        model_boss="gemini-4-hydrogen",
        gemini_api_key=os.getenv("GEMINI_API_KEY"),
    )

    now_t = int(time.time() * 1000)

    # 1. Synthesize candidate signal & market context
    print("\n[1/6] Synthesizing Candidate Technical Signal...")
    signal = CandidateSignal(
        symbol="SOL/USDT",
        strategy="breakout",
        side="LONG",
        entry_price=150.00,
        stop=144.00,
        target=165.00,
        risk_reward=2.50,
        atr=4.00,
        timeframe="1h",
        timestamp=now_t - 3600000,
    )
    print(f"  • Asset: {signal.symbol} | Strategy: {signal.strategy} | Side: {signal.side}")
    print(f"  • Proposed Entry: ${signal.entry_price:.2f} | Stop: ${signal.stop:.2f} | Target: ${signal.target:.2f} ({signal.risk_reward:.2f}R)")

    # 2. Synthesize Market Context
    print("\n[2/6] Compiling Market & Portfolio Context...")
    candles = [
        CandleSummary(
            ts=now_t - (i * 3600000),
            open=145.0 + (i * 0.2),
            high=147.0 + (i * 0.2),
            low=144.5 + (i * 0.2),
            close=146.5 + (i * 0.2),
            volume=8500.0,
        )
        for i in range(20, 0, -1)
    ]
    context = MarketContext(
        btc_regime="BULLISH",
        btc_regime_reason="BTC 4H EMA20 > EMA50, slope positive (+1.8% over 24h)",
        last_20_candles=candles,
        open_positions=[],
        current_equity=1000.0,
        available_cash=1000.0,
        directional_exposure={"LONG": 0, "SHORT": 0},
    )
    print(f"  • BTC 4H Macro Regime: {context.btc_regime} ({context.btc_regime_reason})")
    print(f"  • Portfolio Equity: ${context.current_equity:.2f} | Available Cash: ${context.available_cash:.2f}")

    # 3. Deliberation Execution
    print("\n[3/6] Running AI Desk Multi-Agent Deliberation...")
    client = None

    if not use_live_api or not cfg.gemini_api_key:
        print("  ℹ️ Running with realistic mocked agent outputs (offline simulator mode).")
        from unittest.mock import MagicMock, patch

        mock_manfred_pitch = ManfredPitch(
            thesis="SOL is breaking out above key $150 horizontal resistance with surge in volume and EMA bullish alignment.",
            technical_observations=[
                "Confirmed close above 20-period highest high ($149.80)",
                "Hourly volume is +62% above 20-bar average",
                "EMA50 > EMA200 spread widening constructively",
            ],
            entry_plan=EntryPlan(
                entry=150.00,
                stop=144.00,
                target=165.00,
                risk_reward=2.50,
                horizon_bars=24,
            ),
            confidence=0.88,
            pitch_verdict="PITCH",
        )

        mock_kishore_review = KishoreReview(
            verdict="APPROVE",
            sizing_multiplier=1.0,
            critique="Quantitative audit passes: 3.0x ATR stop ($144.00) sits comfortably below the recent consolidation base ($146.20). BTC 4H macro regime is solidly BULLISH, providing tailwind. Notional cap and portfolio concentration within 1% risk threshold.",
            risk_flags=[
                "Slight downside wick volatility on bar -3 (absorbed)",
            ],
            recommended_action="Execute with standard 1.0x sizing multiplier.",
        )

        mock_citations = [
            Citation(
                title="CoinDesk: Solana Ecosystem TVL Hits 18-Month Peak",
                url="https://www.coindesk.com/markets/solana-defi-tvl-surge",
                snippet="Institutional inflows into Solana staking protocols accelerated this morning.",
            ),
            Citation(
                title="SEC Regulatory Briefing: Digital Asset Enforcement Calendar",
                url="https://www.sec.gov/news/press-release/crypto-updates",
                snippet="No scheduled enforcement actions or regulatory actions targeting Layer-1 ecosystems today.",
            ),
        ]

        mock_jino_verdict = JinoVerdict(
            verdict="EXECUTE",
            catalyst_summary="Macro and catalyst backdrop is clear and supportive. Breaking headlines show expanding institutional DeFi TVL on Solana. No upcoming token unlocks or protocol exploits detected.",
            sentiment="BULLISH",
            risk_event_detected=False,
            veto_reason=None,
            citations=mock_citations,
        )

        with patch("src.ai_desk.agents.manfred.pitch_signal", return_value=(mock_manfred_pitch, "Manfred: Evaluated 20-day high and EMA spread.", 240, 95)), \
             patch("src.ai_desk.agents.kishore.review_pitch", return_value=(mock_kishore_review, "Kishore: Audited stop distance against ATR volatility.", 310, 110)), \
             patch("src.ai_desk.agents.jino.evaluate_catalysts", return_value=(mock_jino_verdict, "Jino: Scanned CoinDesk and SEC feeds via Google Search.", mock_citations, 450, 140)):

            action, mult, session_res = deliberate_candidate_signal(
                cfg=cfg,
                con=con,
                signal=signal,
                context=context,
                client=client,
                hypothetical_shares=1.33,
            )
    else:
        print("  ⚡ Connecting to live Gemini API (google-genai)...")
        action, mult, session_res = deliberate_candidate_signal(
            cfg=cfg,
            con=con,
            signal=signal,
            context=context,
            client=None,
            hypothetical_shares=1.33,
        )

    print(f"  • Deliberation Action: {action} (Consensus: {session_res.get('final_action')})")
    print(f"  • Sizing Multiplier: {mult}x (Mode: {cfg.ai_desk_mode.upper()})")

    # 4. Simulate Counterfactual Shadow Exit
    print("\n[4/6] Replaying Shadow Trade Exit Evaluation...")
    # Generate candles simulating trade hitting target
    target_df = pd.DataFrame([
        {"ts": now_t - 3600000, "open": 150.0, "high": 152.0, "low": 149.5, "close": 151.0, "volume": 1000},
        {"ts": now_t - 1800000, "open": 151.0, "high": 158.0, "low": 150.5, "close": 157.5, "volume": 1500},
        {"ts": now_t, "open": 157.5, "high": 166.0, "low": 156.0, "close": 165.5, "volume": 3000},  # Touches 165.0 target
    ])

    def mock_exit_fn(sub_df, trade, c, as_of_ts=None):
        return {
            "closed": True,
            "exit_ts": now_t,
            "exit_price": 165.0,
            "reason": "target",
        }

    closed_shadows = update_shadow_trades(
        con=con,
        cfg=cfg,
        market_data={"SOL/USDT": target_df},
        simulate_exit_fn=mock_exit_fn,
    )
    if closed_shadows:
        cs = closed_shadows[0]
        print(f"  • Shadow Trade Evaluated: {cs['symbol']} {cs['side']} -> Closed via '{cs['exit_reason']}'")
        print(f"  • Hypothetical Net P&L: ${cs['pnl']:+.2f} ({cs['r_multiple']:.2f}R)")
        print(f"  • Agent Value Added: ${cs['counterfactual_value']:+.2f}")

    # 5. The Boss Weekly Performance Audit
    print("\n[5/6] Running The Boss Weekly Performance Review...")
    mock_boss_review = BossWeeklyReview(
        weekly_pnl=19.55,
        weekly_loss_pct=0.0,
        circuit_breaker_triggered=False,
        circuit_breaker_reason=None,
        grades=[
            AgentGrade(
                agent_name="Manfred",
                grade="A",
                value_added_dollars=19.55,
                commentary="Outstanding technical setup identification. Clean volume expansion thesis played out exactly as projected.",
            ),
            AgentGrade(
                agent_name="Kishore",
                grade="A",
                value_added_dollars=0.00,
                commentary="Disciplined quantitative audit. Correctly validated 3.0x ATR stop padding and preserved full position size.",
            ),
            AgentGrade(
                agent_name="Jino",
                grade="A",
                value_added_dollars=0.00,
                commentary="Flawless real-time grounding search. Verified positive institutional TVL catalysts without false vetoes.",
            ),
        ],
        executive_summary="Desk is operating at peak efficiency in SHADOW mode. Macro regime is supportive and technical edges are translating to positive expectancy.",
        directives=[
            "Maintain current Hybrid stop multipliers (breakout 3.0x ATR, trend 3.75x ATR, short_pullback 1.5x ATR).",
            "Continue observing in AI_DESK_MODE=shadow until 30 live signals are counterfactually audited.",
            "Maintain strict 5% weekly drawdown circuit breaker.",
        ],
    )

    now_t = int(time.time() * 1000)
    cutoff_ts = now_t - (7 * 86_400_000)
    con.execute(
        """INSERT INTO boss_reports
           (report_ts, period_start, period_end, weekly_pnl, weekly_loss_pct,
            circuit_breaker_triggered, grades_json, boss_review_text, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            now_t, cutoff_ts, now_t,
            mock_boss_review.weekly_pnl,
            mock_boss_review.weekly_loss_pct,
            0,
            json.dumps([g.model_dump() for g in mock_boss_review.grades]),
            mock_boss_review.executive_summary,
            time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(now_t / 1000)),
        ),
    )
    con.commit()

    tg_briefing = boss.format_boss_telegram_message(mock_boss_review)
    print("\n" + "-" * 50)
    print("TELEGRAM EXECUTIVE BRIEFING (THE BOSS):")
    print("-" * 50)
    print(tg_briefing)
    print("-" * 50)

    # 6. Generate Dashboards
    print("\n[6/6] Generating Live War Room Dashboard & Feed...")
    write_desk_report(cfg, con)
    flush_feed(con, cfg.desk_feed_path)

    # Validate generated files
    assert desk_html_path.exists(), "docs/desk.html was not created!"
    assert desk_html_path.stat().st_size > 0, "docs/desk.html is empty!"
    assert desk_feed_path.exists(), "docs/desk_feed.json was not created!"
    assert desk_feed_path.stat().st_size > 0, "docs/desk_feed.json is empty!"

    print(f"  ✅ docs/desk.html generated successfully ({desk_html_path.stat().st_size:,} bytes)")
    print(f"  ✅ docs/desk_feed.json generated successfully ({desk_feed_path.stat().st_size:,} bytes)")

    print("\n" + "=" * 70)
    print("🎉 PHASE 4A DRY RUN COMPLETED SUCCESSFULLY!")
    print(f"• Dedicated War Room URL: http://localhost:8080/desk.html")
    print(f"• Live JSON Feed URL:     http://localhost:8080/desk_feed.json")
    print("=" * 70)

    con.close()
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dry run AI Trading Desk")
    parser.add_argument("--live", action="store_true", help="Use live Gemini API instead of mock")
    args = parser.parse_args()
    sys.exit(run_dry_run(use_live_api=args.live))
