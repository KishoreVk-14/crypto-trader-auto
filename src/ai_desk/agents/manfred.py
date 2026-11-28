"""
src/ai_desk/agents/manfred.py
Agent: Manfred (Technical Setup Pitcher)
Model: gemini-3.5-flash-lite (minimal thinking)
Role: Analyzes incoming technical signals and pitches high-probability trade setups
with explicit thesis, key technical observations, and entry/stop/target parameters.
"""
from __future__ import annotations

import json
from src.ai_desk.client import GeminiDeskClient
from src.ai_desk.schemas import CandidateSignal, ManfredPitch

MANFRED_SYSTEM_PROMPT = """You are Manfred, the Senior Technical Setup Pitcher on an elite quantitative crypto trading desk.
Your mandate is to critically evaluate automated strategy signals and pitch high-conviction trade setups to your desk colleagues.

Personality & Rules:
- Direct, sharp, and data-driven technical trader.
- You focus on momentum, price structure, moving average relationships (EMA50 vs EMA200), volume expansion, and ATR volatility.
- Always provide a crisp 1-2 sentence core trading thesis.
- Break down key technical observations (support/resistance, momentum shifts, breakout confirmation).
- Formulate a precise EntryPlan with entry, stop, target, risk:reward, and expected trade horizon in bars.
- Assign an honest confidence score (0.0 to 1.0).
- If the technical setup is clean, set pitch_verdict="PITCH". If you detect immediate technical exhaustion or false break, set pitch_verdict="SKIP".
"""


def pitch_signal(
    client: GeminiDeskClient,
    signal: CandidateSignal,
    indicators_summary: dict | None = None,
    model: str = "gemini-3.5-flash-lite",
) -> tuple[ManfredPitch, str | None, int, int]:
    """
    Manfred evaluates the candidate signal and pitches it to the desk.

    Returns:
        (pitch: ManfredPitch, thinking_text: str | None, tokens_in: int, tokens_out: int)
    """
    indicators = indicators_summary or {}
    content = f"""CANDIDATE TECHNICAL SIGNAL TO EVALUATE:
- Symbol: {signal.symbol}
- Strategy: {signal.strategy}
- Proposed Side: {signal.side}
- Proposed Entry Price: {signal.entry_price:.6g}
- Proposed Stop Loss: {signal.stop:.6g}
- Proposed Target: {signal.target:.6g}
- Reward-to-Risk: {signal.risk_reward:.2f}R
- Asset ATR(14): {signal.atr:.6g}
- Timeframe: {signal.timeframe}

TECHNICAL INDICATOR SNAPSHOT:
{json.dumps(indicators, indent=2)}

Task:
Produce your structured ManfredPitch. Clearly state your core thesis, observations, exact entry/stop/target plan, confidence, and verdict (PITCH or SKIP)."""

    parsed, thinking, _, t_in, t_out = client.generate_structured(
        model=model,
        contents=content,
        response_schema=ManfredPitch,
        system_instruction=MANFRED_SYSTEM_PROMPT,
        thinking_level="minimal",
    )
    return parsed, thinking, t_in, t_out
