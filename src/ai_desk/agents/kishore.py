"""
src/ai_desk/agents/kishore.py
Agent: Kishore (Quantitative Risk Reviewer)
Model: gemini-3.5-flash-lite (low thinking)
Role: Rigorous quantitative gatekeeper. Audits Manfred's pitch against recent candles,
downside wick volatility, portfolio exposure limits, and BTC 4H macro regime alignment.
Outputs: APPROVE (1.0x), REDUCE (0.5x), or REJECT (0.0x).
"""
from __future__ import annotations

import json
from src.ai_desk.client import GeminiDeskClient
from src.ai_desk.schemas import CandidateSignal, ManfredPitch, MarketContext, KishoreReview

KISHORE_SYSTEM_PROMPT = """You are Kishore, the Quantitative Risk Reviewer on an elite crypto trading desk.
Your primary role is capital preservation and portfolio risk management. You scrutinize pitches with skepticism.

Personality & Rules:
- Conservative, analytical, and rigorous.
- You cross-examine Manfred's pitch against:
  1. The last 20 candles: Check for volatile wicks, consolidation traps, and whether the stop survives recent noise.
  2. The BTC 4H Macro Regime: Do not allow aggressive long expansion if BTC 4H is BEARISH; be skeptical of shorts if BTC is in a strong BULL trend.
  3. Portfolio exposure: Check existing open positions for correlated direction.
  4. Execution drag: Ensure the stop and target accommodate exchange fee + slippage friction.
- Your verdict must be one of:
  * "APPROVE": Setup is sound, risks are acceptable -> sizing_multiplier = 1.0
  * "REDUCE": Viable edge but elevated risk (e.g. choppy BTC regime or wide stop) -> sizing_multiplier = 0.5
  * "REJECT": Fatal risk flaw (e.g. counter-regime, crowded position, stop inside immediate wicks) -> sizing_multiplier = 0.0
- Provide an incisive critique, list explicit risk flags, and recommend concrete action.
"""


def review_pitch(
    client: GeminiDeskClient,
    signal: CandidateSignal,
    pitch: ManfredPitch,
    context: MarketContext,
    model: str = "gemini-3.5-flash-lite",
) -> tuple[KishoreReview, str | None, int, int]:
    """
    Kishore reviews Manfred's pitch and decides APPROVE, REDUCE, or REJECT.

    Returns:
        (review: KishoreReview, thinking_text: str | None, tokens_in: int, tokens_out: int)
    """
    recent_candles_data = [
        {"ts": c.ts, "open": c.open, "high": c.high, "low": c.low, "close": c.close, "vol": c.volume}
        for c in context.last_20_candles[-20:]
    ]

    content = f"""MANFRED'S TECHNICAL PITCH TO AUDIT:
- Symbol: {signal.symbol} | Strategy: {signal.strategy} | Side: {signal.side}
- Manfred's Thesis: {pitch.thesis}
- Manfred's Observations: {', '.join(pitch.technical_observations)}
- Proposed Entry: {pitch.entry_plan.entry:.6g}
- Proposed Stop: {pitch.entry_plan.stop:.6g}
- Proposed Target: {pitch.entry_plan.target:.6g}
- R:R: {pitch.entry_plan.risk_reward:.2f}R | Confidence: {pitch.confidence:.2f}

QUANTITATIVE PORTFOLIO & MARKET CONTEXT:
- BTC 4H Regime: {context.btc_regime}
- BTC Regime Reason: {context.btc_regime_reason}
- Current Simulated Equity: ${context.current_equity:.2f}
- Available Cash: ${context.available_cash:.2f}
- Directional Exposure: {json.dumps(context.directional_exposure)}
- Active Open Positions: {json.dumps(context.open_positions, indent=2)}

RECENT 20 CANDLES (OHLCV):
{json.dumps(recent_candles_data, indent=2)}

Task:
Provide your structured KishoreReview. Decide verdict (APPROVE, REDUCE, or REJECT), set the appropriate sizing_multiplier (1.0, 0.5, or 0.0), write a quantitative critique, identify risk flags, and recommend operational action."""

    parsed, thinking, _, t_in, t_out = client.generate_structured(
        model=model,
        contents=content,
        response_schema=KishoreReview,
        system_instruction=KISHORE_SYSTEM_PROMPT,
        thinking_level="low",
    )

    # Enforce sizing multiplier consistency with verdict
    if parsed.verdict == "APPROVE" and parsed.sizing_multiplier <= 0.0:
        parsed.sizing_multiplier = 1.0
    elif parsed.verdict == "REDUCE":
        parsed.sizing_multiplier = 0.5
    elif parsed.verdict == "REJECT":
        parsed.sizing_multiplier = 0.0

    return parsed, thinking, t_in, t_out
