"""
tests/ai_desk/test_agents.py
Unit tests for the 4 AI Trading Desk agents:
- Manfred (gemini-3.5-flash-lite, minimal thinking)
- Kishore (gemini-3.5-flash-lite, low thinking)
- Jino (gemini-4-hydrogen, medium thinking + Google Search Grounding)
- The Boss (pure-Python deterministic circuit breaker, counterfactual grading, weekly report)
"""
from __future__ import annotations

import json
import sqlite3
import time
import unittest
from unittest.mock import MagicMock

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
from src.ai_desk.agents import manfred, kishore, jino, boss
from src.ai_desk.shadow import init_ai_desk_db


class TestAgents(unittest.TestCase):
    def setUp(self):
        self.signal = CandidateSignal(
            symbol="SOL/USDT",
            strategy="breakout",
            side="LONG",
            entry_price=150.0,
            stop=144.0,
            target=165.0,
            risk_reward=2.5,
            atr=4.0,
            timeframe="1h",
            timestamp=1700000000000,
        )

        self.candle = CandleSummary(ts=1700000000000, open=148.0, high=151.0, low=147.5, close=150.0, volume=12000.0)
        self.context = MarketContext(
            btc_regime="BULLISH",
            btc_regime_reason="EMA20 > EMA50, positive slope",
            last_20_candles=[self.candle],
            open_positions=[],
            current_equity=1000.0,
            available_cash=1000.0,
            directional_exposure={"LONG": 0, "SHORT": 0},
        )

    def test_manfred_pitch(self):
        mock_client = MagicMock()
        mock_pitch = ManfredPitch(
            thesis="SOL breaking out above key resistance with strong momentum.",
            technical_observations=["Break above 20-bar high", "ATR expanding"],
            entry_plan=EntryPlan(entry=150.0, stop=144.0, target=165.0, risk_reward=2.5, horizon_bars=24),
            confidence=0.88,
            pitch_verdict="PITCH",
        )
        mock_client.generate_structured.return_value = (mock_pitch, "Thought text", [], 200, 80)

        pitch, thinking, t_in, t_out = manfred.pitch_signal(
            client=mock_client,
            signal=self.signal,
            indicators_summary={"ema50": 145.0, "ema200": 140.0},
        )

        self.assertEqual(pitch.pitch_verdict, "PITCH")
        self.assertEqual(pitch.confidence, 0.88)
        self.assertEqual(thinking, "Thought text")
        self.assertEqual(t_in, 200)
        self.assertEqual(t_out, 80)

        # Verify minimal thinking was requested
        _, kwargs = mock_client.generate_structured.call_args
        self.assertEqual(kwargs.get("thinking_level"), "minimal")

    def test_kishore_review_enforces_multiplier(self):
        mock_client = MagicMock()
        mock_pitch = ManfredPitch(
            thesis="Pitch thesis",
            technical_observations=["Obs1"],
            entry_plan=EntryPlan(entry=150.0, stop=144.0, target=165.0, risk_reward=2.5, horizon_bars=24),
            confidence=0.85,
            pitch_verdict="PITCH",
        )

        # Test Case 1: APPROVE enforces 1.0x even if model returned 0.0
        review_approve = KishoreReview(
            verdict="APPROVE",
            sizing_multiplier=0.0,  # Model mistakenly returned 0
            critique="Clean setup.",
            risk_flags=[],
            recommended_action="Execute full size.",
        )
        mock_client.generate_structured.return_value = (review_approve, "Thought", [], 250, 90)

        rev, _, _, _ = kishore.review_pitch(
            client=mock_client,
            signal=self.signal,
            pitch=mock_pitch,
            context=self.context,
        )
        self.assertEqual(rev.verdict, "APPROVE")
        self.assertEqual(rev.sizing_multiplier, 1.0)
        _, kwargs = mock_client.generate_structured.call_args
        self.assertEqual(kwargs.get("thinking_level"), "low")

        # Test Case 2: REDUCE enforces 0.5x
        review_reduce = KishoreReview(
            verdict="REDUCE",
            sizing_multiplier=1.0,  # Model gave 1.0
            critique="Elevated wick volatility.",
            risk_flags=["Wide wicks"],
            recommended_action="Cut size in half.",
        )
        mock_client.generate_structured.return_value = (review_reduce, "Thought", [], 250, 90)
        rev, _, _, _ = kishore.review_pitch(
            client=mock_client,
            signal=self.signal,
            pitch=mock_pitch,
            context=self.context,
        )
        self.assertEqual(rev.verdict, "REDUCE")
        self.assertEqual(rev.sizing_multiplier, 0.5)

        # Test Case 3: REJECT enforces 0.0x
        review_reject = KishoreReview(
            verdict="REJECT",
            sizing_multiplier=0.5,
            critique="Adverse BTC regime.",
            risk_flags=["BTC Bearish"],
            recommended_action="Stand aside.",
        )
        mock_client.generate_structured.return_value = (review_reject, "Thought", [], 250, 90)
        rev, _, _, _ = kishore.review_pitch(
            client=mock_client,
            signal=self.signal,
            pitch=mock_pitch,
            context=self.context,
        )
        self.assertEqual(rev.verdict, "REJECT")
        self.assertEqual(rev.sizing_multiplier, 0.0)

    def test_jino_evaluate_catalysts(self):
        mock_client = MagicMock()
        mock_pitch = ManfredPitch(
            thesis="Pitch thesis",
            technical_observations=["Obs"],
            entry_plan=EntryPlan(entry=150.0, stop=144.0, target=165.0, risk_reward=2.5, horizon_bars=24),
            confidence=0.85,
            pitch_verdict="PITCH",
        )
        mock_review = KishoreReview(
            verdict="APPROVE",
            sizing_multiplier=1.0,
            critique="Clean.",
            risk_flags=[],
            recommended_action="Execute.",
        )
        mock_citation = Citation(
            title="CoinTelegraph News",
            url="https://cointelegraph.com/sol-ecosystem",
            snippet="Solana DeFi activity surges to annual highs.",
        )
        mock_verdict = JinoVerdict(
            verdict="EXECUTE",
            catalyst_summary="No negative news, high ecosystem activity.",
            sentiment="BULLISH",
            risk_event_detected=False,
            veto_reason=None,
            citations=[],
        )
        mock_client.generate_structured.return_value = (mock_verdict, "Thought", [mock_citation], 400, 150)

        jv, thinking, citations, t_in, t_out = jino.evaluate_catalysts(
            client=mock_client,
            signal=self.signal,
            pitch=mock_pitch,
            kishore_review=mock_review,
        )

        self.assertEqual(jv.verdict, "EXECUTE")
        self.assertEqual(jv.sentiment, "BULLISH")
        self.assertEqual(len(jv.citations), 1)
        self.assertEqual(jv.citations[0].url, "https://cointelegraph.com/sol-ecosystem")

        # Verify Google Search grounding and medium thinking were requested
        _, kwargs = mock_client.generate_structured.call_args
        self.assertEqual(kwargs.get("thinking_level"), "medium")
        self.assertTrue(kwargs.get("enable_search"))

    def test_boss_circuit_breaker_deterministic(self):
        con = sqlite3.connect(":memory:")
        con.execute("""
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
        con.execute("""
            CREATE TABLE market_candles (
                symbol TEXT,
                ts INTEGER,
                close REAL
            )
        """)

        now_t = int(time.time() * 1000)

        # Scenario 1: Losses are 20 USDT on 1000 start equity = 2% loss (< 5% max allowed)
        con.execute(
            "INSERT INTO trades (symbol, side, entry_price, shares, pnl, status, exit_ts) VALUES ('ETH/USDT', 'LONG', 2500, 1, -20.0, 'closed', ?)",
            (now_t - 3600000,),
        )
        con.commit()

        tripped, pnl, loss_pct, reason = boss.evaluate_weekly_circuit_breaker(con, start_equity=1000.0, max_loss_pct=0.05, as_of_ts=now_t)
        self.assertFalse(tripped)
        self.assertAlmostEqual(pnl, -20.0)
        self.assertAlmostEqual(loss_pct, 0.02)
        self.assertIn("Weekly risk normal", reason)

        # Scenario 2: Add another loss of -40 USDT -> total loss = -60 USDT (6.0% > 5% max allowed)
        con.execute(
            "INSERT INTO trades (symbol, side, entry_price, shares, pnl, status, exit_ts) VALUES ('SOL/USDT', 'LONG', 150, 1, -40.0, 'closed', ?)",
            (now_t - 7200000,),
        )
        con.commit()

        tripped, pnl, loss_pct, reason = boss.evaluate_weekly_circuit_breaker(con, start_equity=1000.0, max_loss_pct=0.05, as_of_ts=now_t)
        self.assertTrue(tripped)
        self.assertAlmostEqual(pnl, -60.0)
        self.assertAlmostEqual(loss_pct, 0.06)
        self.assertIn("CIRCUIT BREAKER TRIPPED", reason)

    def test_boss_compute_counterfactual_metrics(self):
        con = sqlite3.connect(":memory:")
        init_ai_desk_db(con)
        con.execute("""
            CREATE TABLE trades (
                id INTEGER PRIMARY KEY,
                pnl REAL,
                status TEXT,
                exit_ts INTEGER
            )
        """)

        now_t = int(time.time() * 1000)
        cutoff_ts = now_t - (7 * 86_400_000)

        # Kishore vetoed a losing trade (saved $25 -> cf_val = +25.0)
        con.execute(
            """INSERT INTO shadow_trades
               (session_id, symbol, strategy, side, entry_ts, entry_price, stop, target,
                shares, vetoed_by, action_taken, status, exit_ts, pnl, counterfactual_value, created_at)
               VALUES ('s1', 'ETH/USDT', 'breakout', 'LONG', ?, 2500, 2450, 2600, 1, 'kishore', 'VETOED', 'closed', ?, -25.0, 25.0, ?)""",
            (now_t - 50000, now_t - 10000, now_t - 50000),
        )

        # Kishore reduced a winning trade (missed $10 -> cf_val = -10.0)
        con.execute(
            """INSERT INTO shadow_trades
               (session_id, symbol, strategy, side, entry_ts, entry_price, stop, target,
                shares, vetoed_by, action_taken, status, exit_ts, pnl, counterfactual_value, created_at)
               VALUES ('s2', 'SOL/USDT', 'breakout', 'LONG', ?, 150, 145, 160, 1, 'kishore', 'REDUCED', 'closed', ?, 20.0, -10.0, ?)""",
            (now_t - 40000, now_t - 5000, now_t - 40000),
        )

        # Jino vetoed a losing trade (saved $40 -> cf_val = +40.0)
        con.execute(
            """INSERT INTO shadow_trades
               (session_id, symbol, strategy, side, entry_ts, entry_price, stop, target,
                shares, vetoed_by, action_taken, status, exit_ts, pnl, counterfactual_value, created_at)
               VALUES ('s3', 'DOGE/USDT', 'short_pullback', 'SHORT', ?, 0.15, 0.16, 0.13, 1000, 'jino', 'VETOED', 'closed', ?, -40.0, 40.0, ?)""",
            (now_t - 30000, now_t - 2000, now_t - 30000),
        )

        # Executed trades row
        con.execute("INSERT INTO trades (pnl, status, exit_ts) VALUES (35.0, 'closed', ?)", (now_t - 8000,))
        con.commit()

        metrics = boss.compute_counterfactual_metrics(con, cutoff_ts)

        self.assertEqual(metrics["kishore"]["vetoed_count"], 1)
        self.assertEqual(metrics["kishore"]["reduced_count"], 1)
        self.assertAlmostEqual(metrics["kishore"]["saved_dollars"], 25.0)
        self.assertAlmostEqual(metrics["kishore"]["missed_dollars"], 10.0)
        self.assertAlmostEqual(metrics["kishore"]["net_value_added"], 15.0)

        self.assertEqual(metrics["jino"]["vetoed_count"], 1)
        self.assertAlmostEqual(metrics["jino"]["saved_dollars"], 40.0)
        self.assertAlmostEqual(metrics["jino"]["net_value_added"], 40.0)

        self.assertAlmostEqual(metrics["manfred"]["executed_pnl"], 35.0)
        self.assertAlmostEqual(metrics["manfred"]["shadow_pnl"], -45.0)

    def test_boss_weekly_review_and_telegram_formatting(self):
        con = sqlite3.connect(":memory:")
        init_ai_desk_db(con)
        con.execute("CREATE TABLE trades (id INTEGER PRIMARY KEY, symbol TEXT, side TEXT, entry_price REAL, shares REAL, pnl REAL, status TEXT, exit_ts INTEGER)")
        con.execute("CREATE TABLE market_candles (symbol TEXT, ts INTEGER, close REAL)")

        mock_client = MagicMock()
        mock_review = BossWeeklyReview(
            weekly_pnl=0.0,  # Will be overwritten by deterministic calculation
            weekly_loss_pct=0.0,
            circuit_breaker_triggered=False,
            circuit_breaker_reason=None,
            grades=[
                AgentGrade(agent_name="Manfred", grade="B", value_added_dollars=20.0, commentary="Good setups."),
                AgentGrade(agent_name="Kishore", grade="A", value_added_dollars=15.0, commentary="Excellent vetoes."),
                AgentGrade(agent_name="Jino", grade="A", value_added_dollars=40.0, commentary="Saved big loss on hack news."),
            ],
            executive_summary="Solid risk posture across the board.",
            directives=["Keep hybrid 3.0x ATR stops", "Monitor SOL support"],
        )
        mock_client.generate_structured.return_value = (mock_review, "Thought", [], 500, 200)

        now_t = int(time.time() * 1000)
        review, t_in, t_out = boss.generate_boss_review(
            client=mock_client,
            con=con,
            start_equity=1000.0,
            as_of_ts=now_t,
        )

        self.assertEqual(review.grades[1].agent_name, "Kishore")
        self.assertEqual(review.grades[1].grade, "A")
        self.assertFalse(review.circuit_breaker_triggered)

        # Check DB row created in boss_reports
        row = con.execute("SELECT weekly_pnl, grades_json FROM boss_reports").fetchone()
        self.assertIsNotNone(row)

        # Test Telegram message formatting
        tg_msg = boss.format_boss_telegram_message(review)
        self.assertIn("WEEKLY TRADING DESK REVIEW", tg_msg)
        self.assertIn("Agent Report Card", tg_msg)
        self.assertIn("RISK STATUS: NORMAL", tg_msg)


if __name__ == "__main__":
    unittest.main()
