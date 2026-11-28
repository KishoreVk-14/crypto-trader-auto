"""
tests/ai_desk/test_schemas.py
Comprehensive unit tests for Pydantic models and schemas used across the AI Trading Desk.
"""
from __future__ import annotations

import unittest
from pydantic import ValidationError

from src.ai_desk.schemas import (
    CandidateSignal,
    CandleSummary,
    MarketContext,
    EntryPlan,
    ManfredPitch,
    KishoreReview,
    Citation,
    JinoVerdict,
    AgentGrade,
    BossWeeklyReview,
    DeskSessionRecord,
    DeskMessageRecord,
    ShadowTradeRecord,
)


class TestSchemas(unittest.TestCase):
    def test_candidate_signal_valid(self):
        sig = CandidateSignal(
            symbol="ETH/USDT",
            strategy="breakout",
            side="LONG",
            entry_price=2500.0,
            stop=2400.0,
            target=2750.0,
            risk_reward=2.5,
            atr=50.0,
            timeframe="1h",
            timestamp=1700000000000,
        )
        self.assertEqual(sig.symbol, "ETH/USDT")
        self.assertEqual(sig.side, "LONG")
        self.assertEqual(sig.risk_reward, 2.5)

    def test_candidate_signal_invalid_side(self):
        with self.assertRaises(ValidationError):
            CandidateSignal(
                symbol="ETH/USDT",
                strategy="breakout",
                side="SIDEWAYS",  # Must be LONG or SHORT
                entry_price=2500.0,
                stop=2400.0,
                target=2750.0,
                risk_reward=2.5,
                atr=50.0,
                timestamp=1700000000000,
            )

    def test_market_context_and_candle_summary(self):
        c1 = CandleSummary(ts=1000, open=100.0, high=105.0, low=99.0, close=104.0, volume=500.0)
        ctx = MarketContext(
            btc_regime="BULLISH",
            btc_regime_reason="EMA20 > EMA50 and positive slope",
            last_20_candles=[c1],
            open_positions=[{"symbol": "SOL/USDT", "side": "LONG", "pnl": 12.5}],
            current_equity=1050.0,
            available_cash=850.0,
            directional_exposure={"LONG": 1, "SHORT": 0},
        )
        self.assertEqual(ctx.btc_regime, "BULLISH")
        self.assertEqual(len(ctx.last_20_candles), 1)
        self.assertEqual(ctx.directional_exposure["LONG"], 1)

    def test_manfred_pitch_valid_and_bounds(self):
        plan = EntryPlan(
            entry=2500.0,
            stop=2400.0,
            target=2750.0,
            risk_reward=2.5,
            horizon_bars=24,
        )
        pitch = ManfredPitch(
            thesis="Clean 20-day high breakout with expanding volume.",
            technical_observations=["EMA50 > EMA200", "Volume +45% above 20-bar avg"],
            entry_plan=plan,
            confidence=0.85,
            pitch_verdict="PITCH",
        )
        self.assertEqual(pitch.confidence, 0.85)
        self.assertEqual(pitch.pitch_verdict, "PITCH")

        # Confidence out of bounds (< 0.0 or > 1.0)
        with self.assertRaises(ValidationError):
            ManfredPitch(
                thesis="Invalid confidence",
                technical_observations=[],
                entry_plan=plan,
                confidence=1.5,
                pitch_verdict="PITCH",
            )

    def test_kishore_review_valid(self):
        review = KishoreReview(
            verdict="APPROVE",
            sizing_multiplier=1.0,
            critique="Volatile wick risk is low, BTC regime is supportive.",
            risk_flags=[],
            recommended_action="Execute with standard 1.0x sizing.",
        )
        self.assertEqual(review.verdict, "APPROVE")
        self.assertEqual(review.sizing_multiplier, 1.0)

        # Invalid verdict
        with self.assertRaises(ValidationError):
            KishoreReview(
                verdict="MAYBE",  # Must be APPROVE, REDUCE, or REJECT
                critique="...",
                recommended_action="...",
            )

    def test_jino_verdict_and_citations(self):
        citation = Citation(
            title="CoinDesk Breaking News",
            url="https://coindesk.com/article-123",
            snippet="Ethereum Layer 2 TVL hits record high.",
        )
        jv = JinoVerdict(
            verdict="EXECUTE",
            catalyst_summary="No hostile events; positive macro sentiment.",
            sentiment="BULLISH",
            risk_event_detected=False,
            veto_reason=None,
            citations=[citation],
        )
        self.assertEqual(jv.verdict, "EXECUTE")
        self.assertEqual(len(jv.citations), 1)
        self.assertEqual(jv.citations[0].url, "https://coindesk.com/article-123")

        # VETO with reason
        jv_veto = JinoVerdict(
            verdict="VETO",
            catalyst_summary="Critical smart contract vulnerability reported.",
            sentiment="BEARISH",
            risk_event_detected=True,
            veto_reason="Emergency protocol freeze imminent.",
        )
        self.assertEqual(jv_veto.verdict, "VETO")
        self.assertTrue(jv_veto.risk_event_detected)
        self.assertIn("Emergency", jv_veto.veto_reason)

    def test_boss_weekly_review_and_grades(self):
        grade_m = AgentGrade(agent_name="Manfred", grade="A", value_added_dollars=45.0, commentary="Great setups.")
        grade_k = AgentGrade(agent_name="Kishore", grade="B", value_added_dollars=15.0, commentary="Good risk filter.")
        grade_j = AgentGrade(agent_name="Jino", grade="A", value_added_dollars=30.0, commentary="Saved 1 loss.")

        boss_rev = BossWeeklyReview(
            weekly_pnl=90.0,
            weekly_loss_pct=0.0,
            circuit_breaker_triggered=False,
            circuit_breaker_reason=None,
            grades=[grade_m, grade_k, grade_j],
            executive_summary="Solid week with positive risk-adjusted returns across all strategies.",
            directives=["Maintain current hybrid stop multipliers", "Monitor upcoming FOMC release"],
        )
        self.assertFalse(boss_rev.circuit_breaker_triggered)
        self.assertEqual(len(boss_rev.grades), 3)
        self.assertEqual(boss_rev.grades[0].grade, "A")

    def test_database_records_serialization(self):
        session_rec = DeskSessionRecord(
            session_id="desk_ETH_USDT_breakout_1000",
            timestamp=1000,
            symbol="ETH/USDT",
            strategy="breakout",
            side="LONG",
            entry_price=2500.0,
            stop=2400.0,
            target=2750.0,
            status="completed",
            manfred_verdict="PITCH",
            kishore_verdict="APPROVE",
            jino_verdict="EXECUTE",
            final_action="EXECUTE",
            sizing_multiplier=1.0,
            tokens_input=450,
            tokens_output=120,
            tokens_total=570,
            created_at="2026-11-22 10:00:00 UTC",
        )
        dump = session_rec.model_dump()
        self.assertEqual(dump["session_id"], "desk_ETH_USDT_breakout_1000")
        self.assertEqual(dump["tokens_total"], 570)

        msg_rec = DeskMessageRecord(
            session_id="desk_ETH_USDT_breakout_1000",
            agent_name="Manfred",
            role="Technical Setup Pitcher",
            content="Pitching ETH breakout.",
            structured_json='{"thesis": "test"}',
            thinking_text="Thinking process...",
            citations_json=None,
            created_at=1001,
        )
        self.assertEqual(msg_rec.agent_name, "Manfred")

        shadow_rec = ShadowTradeRecord(
            session_id="desk_ETH_USDT_breakout_1000",
            symbol="ETH/USDT",
            strategy="breakout",
            side="LONG",
            entry_ts=1000,
            entry_price=2500.0,
            stop=2400.0,
            target=2750.0,
            shares=0.1,
            vetoed_by="kishore",
            action_taken="VETOED",
            status="open",
            created_at=1002,
        )
        self.assertEqual(shadow_rec.vetoed_by, "kishore")
        self.assertEqual(shadow_rec.status, "open")


if __name__ == "__main__":
    unittest.main()
