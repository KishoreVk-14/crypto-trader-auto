"""
src/ai_desk/schemas.py
Pydantic data models and schemas for the Gemini AI Trading Desk.
Strict typing for multi-agent structured outputs, market context, and counterfactual tracking.
"""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Technical Signal & Market Context
# --------------------------------------------------------------------------- #
class CandidateSignal(BaseModel):
    """Technical setup that fired from the quantitative strategy scanner."""
    symbol: str = Field(description="Trading pair symbol, e.g. BTC/USDT")
    strategy: str = Field(description="Strategy name, e.g. breakout, regime_switch, short_pullback")
    side: Literal["LONG", "SHORT"] = Field(description="Direction of the proposed trade")
    entry_price: float = Field(description="Proposed entry price")
    stop: float = Field(description="Initial protective stop price")
    target: float = Field(description="Target exit price")
    risk_reward: float = Field(description="Reward to risk ratio (e.g. 2.5)")
    atr: float = Field(description="Average True Range at signal bar")
    timeframe: str = Field(default="1h", description="Candle timeframe")
    timestamp: int = Field(description="Timestamp in milliseconds of signal bar")


class CandleSummary(BaseModel):
    """OHLCV summary for a single candle."""
    ts: int
    open: float
    high: float
    low: float
    close: float
    volume: float


class MarketContext(BaseModel):
    """Comprehensive market state provided to the AI Desk agents."""
    btc_regime: str = Field(description="BTC 4H macro regime (BULLISH, BEARISH, NEUTRAL)")
    btc_regime_reason: str = Field(description="Quantitative reason for BTC 4H regime")
    last_20_candles: list[CandleSummary] = Field(default_factory=list, description="Recent 20 completed candles")
    open_positions: list[dict] = Field(default_factory=list, description="Currently open live paper positions")
    current_equity: float = Field(default=1000.0, description="Current simulated equity")
    available_cash: float = Field(default=1000.0, description="Available unleveraged cash")
    directional_exposure: dict = Field(default_factory=dict, description="Active LONG and SHORT count")


# --------------------------------------------------------------------------- #
# Manfred: Technical Pitcher
# --------------------------------------------------------------------------- #
class EntryPlan(BaseModel):
    """Proposed trade execution parameters."""
    entry: float = Field(description="Proposed entry limit or market price")
    stop: float = Field(description="Protective stop level")
    target: float = Field(description="Profit target level")
    risk_reward: float = Field(description="Reward-to-risk ratio")
    horizon_bars: int = Field(default=24, description="Anticipated trade horizon in candles")


class ManfredPitch(BaseModel):
    """Structured technical pitch from Manfred (Technical Setup Pitcher)."""
    thesis: str = Field(description="Concise 1-2 sentence core technical trade thesis")
    technical_observations: list[str] = Field(
        description="Key observations regarding price action, moving averages, volume, momentum"
    )
    entry_plan: EntryPlan = Field(description="Calculated entry, stop, and target plan")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score between 0.0 and 1.0")
    pitch_verdict: Literal["PITCH", "SKIP"] = Field(
        default="PITCH",
        description="PITCH if the technical setup is sound, SKIP if flawed"
    )


# --------------------------------------------------------------------------- #
# Kishore: Quantitative Risk Reviewer
# --------------------------------------------------------------------------- #
class KishoreReview(BaseModel):
    """Structured quantitative critique and risk verdict from Kishore."""
    verdict: Literal["APPROVE", "REDUCE", "REJECT"] = Field(
        description="APPROVE (1.0x size), REDUCE (0.5x size due to elevated risk), or REJECT (0.0x size)"
    )
    sizing_multiplier: float = Field(
        default=1.0,
        description="1.0 for APPROVE, 0.5 for REDUCE, 0.0 for REJECT"
    )
    critique: str = Field(
        description="Detailed quantitative assessment of volatility, stop validity, regime alignment"
    )
    risk_flags: list[str] = Field(
        default_factory=list,
        description="Identified risk factors (e.g. adverse BTC regime, wide stop, fee drag)"
    )
    recommended_action: str = Field(
        description="Specific operational recommendation for the trading desk"
    )


# --------------------------------------------------------------------------- #
# Jino: Macro / News & Catalyst Sentinel
# --------------------------------------------------------------------------- #
class Citation(BaseModel):
    """Source citation extracted from Google Search grounding metadata."""
    title: str = Field(description="Title of the source publication or article")
    url: str = Field(description="Direct URL to the source")
    snippet: str = Field(description="Relevant text quote or snippet supporting the observation")


class JinoVerdict(BaseModel):
    """Structured macro, news, and catalyst verdict from Jino."""
    verdict: Literal["EXECUTE", "VETO"] = Field(
        description="EXECUTE if clear of high-risk catalysts; VETO if critical breaking negative risk"
    )
    catalyst_summary: str = Field(
        description="Summary of breaking news, macro events, token unlocks, or regulatory updates"
    )
    sentiment: Literal["BULLISH", "BEARISH", "NEUTRAL"] = Field(
        default="NEUTRAL",
        description="Overall macro and breaking sentiment for the asset"
    )
    risk_event_detected: bool = Field(
        default=False,
        description="True if an imminent black-swan, exploit, or high-volatility event is detected"
    )
    veto_reason: str | None = Field(
        default=None,
        description="Explicit explanation if trade is VETOED; None if EXECUTE"
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Grounding search citation sources with clickable URLs"
    )


# --------------------------------------------------------------------------- #
# The Boss: Weekly Review & Circuit Breaker
# --------------------------------------------------------------------------- #
class AgentGrade(BaseModel):
    """Performance evaluation for an individual AI desk agent."""
    agent_name: str = Field(description="Name of the agent (Manfred, Kishore, or Jino)")
    grade: Literal["A", "B", "C", "D", "F"] = Field(description="Performance letter grade")
    value_added_dollars: float = Field(description="Net simulated P&L saved or gained by this agent")
    commentary: str = Field(description="Qualitative performance assessment and coaching")


class BossWeeklyReview(BaseModel):
    """Structured weekly review and scorecard produced by The Boss."""
    weekly_pnl: float = Field(description="Total realized + unrealized weekly P&L in USDT")
    weekly_loss_pct: float = Field(description="Weekly loss percentage relative to start equity")
    circuit_breaker_triggered: bool = Field(
        description="True if weekly loss exceeds maximum allowed threshold"
    )
    circuit_breaker_reason: str | None = Field(
        default=None,
        description="Explanation if circuit breaker is active"
    )
    grades: list[AgentGrade] = Field(
        default_factory=list,
        description="Report card grades for Manfred, Kishore, and Jino"
    )
    executive_summary: str = Field(
        description="High-level portfolio management review and market conditions"
    )
    directives: list[str] = Field(
        default_factory=list,
        description="Actionable strategic directives for the coming week"
    )


# --------------------------------------------------------------------------- #
# Database Session & Shadow Records
# --------------------------------------------------------------------------- #
class DeskSessionRecord(BaseModel):
    """Record of a complete AI Desk deliberation session."""
    session_id: str
    timestamp: int
    symbol: str
    strategy: str
    side: str
    entry_price: float
    stop: float
    target: float
    status: str  # 'completed', 'vetoed', 'fallback', 'circuit_breaker'
    manfred_verdict: str | None = None
    kishore_verdict: str | None = None
    jino_verdict: str | None = None
    final_action: str  # 'EXECUTE', 'REDUCE', 'VETO', 'CIRCUIT_BREAKER', 'FALLBACK'
    sizing_multiplier: float = 1.0
    tokens_input: int = 0
    tokens_output: int = 0
    tokens_total: int = 0
    created_at: str


class DeskMessageRecord(BaseModel):
    """Individual agent dialogue entry in a desk session."""
    id: int | None = None
    session_id: str
    agent_name: str
    role: str
    content: str
    structured_json: str
    thinking_text: str | None = None
    citations_json: str | None = None
    created_at: int


class ShadowTradeRecord(BaseModel):
    """Counterfactual paper trade tracked for performance evaluation."""
    id: int | None = None
    session_id: str
    trade_id: int | None = None
    symbol: str
    strategy: str
    side: str
    entry_ts: int
    entry_price: float
    stop: float
    target: float
    shares: float
    vetoed_by: str  # 'kishore', 'jino', 'circuit_breaker', 'none'
    action_taken: str  # 'VETOED', 'REDUCED', 'EXECUTED'
    status: str  # 'open', 'closed'
    exit_ts: int | None = None
    exit_price: float | None = None
    exit_reason: str | None = None
    pnl: float | None = None
    r_multiple: float | None = None
    counterfactual_value: float | None = None
    created_at: int
