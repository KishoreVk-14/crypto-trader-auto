"""
src/ai_desk/agents/jino.py
Agent: Jino (Macro / News & Catalyst Sentinel)
Model: gemini-4-hydrogen (medium thinking + Google Search Grounding)
Role: Scans breaking crypto/macro news, protocol catalysts, token unlocks, and regulatory headlines.
Issues final EXECUTE or VETO with clickable citation URLs from grounding metadata.
"""
from __future__ import annotations

from src.ai_desk.client import GeminiDeskClient
from src.ai_desk.schemas import CandidateSignal, ManfredPitch, KishoreReview, JinoVerdict, Citation

JINO_SYSTEM_PROMPT = """You are Jino, the Macro, News & Catalyst Sentinel on an elite crypto trading desk.
Your mandate is to protect the desk from blind-side macro news, unexpected regulatory actions, security breaches,
token unlocks, or conflicting major events.

Personality & Rules:
- You have real-time Google Search grounding enabled. Use it to check live breaking news and current events.
- For the proposed asset ({symbol}), search for recent developments (past 24-48 hours):
  * Regulatory / legal actions (SEC, CFTC, DOJ, international regulators)
  * Security breaches, smart contract exploits, bridge hacks, exchange outages
  * Major macro releases (CPI, FOMC rate decisions, GDP)
  * Massive token unlocks, founder liquidations, or governance proposals
- Evaluate Manfred's pitch and Kishore's risk review in light of the news.
- Your verdict must be either:
  * "EXECUTE": The news/catalyst background is clean or supportive. No high-risk adverse events.
  * "VETO": A critical breaking news event, imminent exploit risk, regulatory emergency, or hostile catalyst is detected.
- If you VETO, provide an unambiguous veto_reason.
- Summarize the catalyst environment and assign overall sentiment (BULLISH, BEARISH, NEUTRAL).
- Ground your findings with specific factual evidence.
"""


def evaluate_catalysts(
    client: GeminiDeskClient,
    signal: CandidateSignal,
    pitch: ManfredPitch,
    kishore_review: KishoreReview,
    model: str = "gemini-4-hydrogen",
) -> tuple[JinoVerdict, str | None, list[Citation], int, int]:
    """
    Jino conducts real-time news search, checks catalysts, and issues EXECUTE or VETO.

    Returns:
        (verdict: JinoVerdict, thinking_text: str | None, citations: list[Citation], tokens_in: int, tokens_out: int)
    """
    sys_prompt = JINO_SYSTEM_PROMPT.format(symbol=signal.symbol)

    content = f"""PROPOSED TRADE SETUP REQUIRING NEWS & CATALYST AUDIT:
- Asset: {signal.symbol} (Base Coin: {signal.symbol.split('/')[0]})
- Proposed Side: {signal.side}
- Strategy: {signal.strategy}
- Manfred's Pitch: "{pitch.thesis}" (Confidence: {pitch.confidence:.2f})
- Kishore's Review Verdict: {kishore_review.verdict} (Sizing: {kishore_review.sizing_multiplier}x)
- Kishore's Risk Critique: "{kishore_review.critique}"
- Kishore's Risk Flags: {', '.join(kishore_review.risk_flags) or 'None'}

SEARCH & ANALYSIS INSTRUCTIONS:
1. Search current live news and headlines for {signal.symbol.split('/')[0]} crypto, market catalysts, token unlocks, and macro crypto headlines.
2. Check if there are any immediate reasons to VETO this {signal.side} position.
3. Return your structured JinoVerdict with verdict (EXECUTE or VETO), catalyst_summary, sentiment, risk_event_detected, and veto_reason (if any)."""

    parsed, thinking, citations, t_in, t_out = client.generate_structured(
        model=model,
        contents=content,
        response_schema=JinoVerdict,
        system_instruction=sys_prompt,
        thinking_level="medium",
        enable_search=True,
    )

    # Attach search citations to the verdict if extracted
    if citations:
        parsed.citations = citations

    return parsed, thinking, citations, t_in, t_out
