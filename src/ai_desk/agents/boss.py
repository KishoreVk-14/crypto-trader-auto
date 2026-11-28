"""
src/ai_desk/agents/boss.py
Agent: The Boss (Chief Risk Officer & Head of Trading Desk)
Model: gemini-4-hydrogen
Trigger: python3 paper_trader.py boss_review (and daily maintenance)
Role:
1. Enforces a deterministic pure-Python weekly max-loss circuit breaker (BOSS_MAX_WEEKLY_LOSS_PCT=0.05).
   Never imposes a forced profit quota.
2. Evaluates counterfactual shadow outcomes to compute exact dollar Value Added by Kishore & Jino.
3. Generates structured agent report cards (grades A-F) and strategic directives.
4. Sends weekly executive briefings via Telegram.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import time
from typing import TYPE_CHECKING

from src.ai_desk.client import GeminiDeskClient
from src.ai_desk.schemas import BossWeeklyReview, AgentGrade

if TYPE_CHECKING:
    import paper_trader as pt

log = logging.getLogger("ai_desk.boss")

BOSS_SYSTEM_PROMPT = """You are The Boss, Chief Risk Officer and Head of Trading on an elite quantitative crypto trading desk.
You oversee Manfred (Technical Pitcher), Kishore (Risk Reviewer), and Jino (Macro/News Sentinel).

Your mandate:
1. Enforce strict capital protection. You hold the team accountable for risk-adjusted returns and dollar value added.
2. Grade each agent (A, B, C, D, or F) strictly using the provided counterfactual shadow performance ledger:
   * Kishore's grade reflects how much money his VETOs and REDUCE decisions saved (avoided losses) vs missed profits.
   * Jino's grade reflects whether his macro/news VETOs protected capital from black swans or unnecessarily blocked winners.
   * Manfred's grade reflects the win rate and expected value of his pitched setups.
3. Deliver a concise, no-nonsense executive summary of portfolio health, market regime conditions, and clear directives.
4. You NEVER impose forced profit quotas; risk management and positive expectancy are your sole metrics.
"""


def evaluate_weekly_circuit_breaker(
    con: sqlite3.Connection,
    start_equity: float,
    max_loss_pct: float = 0.05,
    as_of_ts: int | None = None,
) -> tuple[bool, float, float, str]:
    """
    Deterministic Python circuit breaker check.
    Computes trailing 7-day realized P&L + open position mark-to-market.
    Trips if trailing 7-day net loss exceeds max_loss_pct * start_equity.

    Returns:
        (circuit_breaker_triggered: bool, weekly_pnl: float, weekly_loss_pct: float, reason: str)
    """
    now_t = as_of_ts or int(time.time() * 1000)
    cutoff_ts = now_t - (7 * 86_400_000)  # Trailing 7 days in ms

    # Realized P&L from closed trades in trailing 7 days
    row = con.execute(
        "SELECT COALESCE(SUM(pnl), 0.0) FROM trades WHERE status='closed' AND exit_ts >= ?",
        (cutoff_ts,),
    ).fetchone()
    realized_pnl = float(row[0]) if row else 0.0

    # Unrealized P&L from open trades
    # (Conservatively using current mark-to-market if available)
    open_trades = con.execute(
        "SELECT symbol, side, entry_price, shares FROM trades WHERE status='open'"
    ).fetchall()
    unrealized_pnl = 0.0
    for sym, side, entry_px, shares in open_trades:
        # Check latest candle close for symbol
        c_row = con.execute(
            "SELECT close FROM market_candles WHERE symbol=? ORDER BY ts DESC LIMIT 1",
            (sym,),
        ).fetchone()
        if c_row:
            cur_px = float(c_row[0])
            pos_pl = (cur_px - entry_px) * shares if side == "LONG" else (entry_px - cur_px) * shares
            unrealized_pnl += pos_pl

    weekly_pnl = realized_pnl + unrealized_pnl
    weekly_loss_pct = -weekly_pnl / start_equity if weekly_pnl < 0 else 0.0
    max_loss_allowed = max_loss_pct * start_equity

    if weekly_pnl < -max_loss_allowed:
        reason = (
            f"CIRCUIT BREAKER TRIPPED: Trailing 7-day loss is ${abs(weekly_pnl):.2f} "
            f"({weekly_loss_pct:.1%}), exceeding the {max_loss_pct:.1%} limit (${max_loss_allowed:.2f})."
        )
        return True, weekly_pnl, weekly_loss_pct, reason

    reason = (
        f"Weekly risk normal: Trailing 7-day P&L is ${weekly_pnl:+.2f} "
        f"({weekly_loss_pct:.1%} loss), within the {max_loss_pct:.1%} limit."
    )
    return False, weekly_pnl, weekly_loss_pct, reason


def compute_counterfactual_metrics(
    con: sqlite3.Connection,
    cutoff_ts: int,
) -> dict:
    """
    Queries closed shadow_trades and executed trades to compute dollar Value Added per agent.
    """
    rows = con.execute(
        """SELECT vetoed_by, action_taken, pnl, counterfactual_value
           FROM shadow_trades
           WHERE status='closed' AND exit_ts >= ?""",
        (cutoff_ts,),
    ).fetchall()

    metrics = {
        "kishore": {"vetoed_count": 0, "reduced_count": 0, "saved_dollars": 0.0, "missed_dollars": 0.0, "net_value_added": 0.0},
        "jino": {"vetoed_count": 0, "saved_dollars": 0.0, "missed_dollars": 0.0, "net_value_added": 0.0},
        "manfred": {"pitched_total": 0, "executed_pnl": 0.0, "shadow_pnl": 0.0},
    }

    for vetoed_by, action, pnl, cf_val in rows:
        pnl = float(pnl or 0.0)
        cf_val = float(cf_val or 0.0)

        if vetoed_by == "kishore":
            if action == "VETOED":
                metrics["kishore"]["vetoed_count"] += 1
            elif action == "REDUCED":
                metrics["kishore"]["reduced_count"] += 1

            if cf_val >= 0:
                metrics["kishore"]["saved_dollars"] += cf_val
            else:
                metrics["kishore"]["missed_dollars"] += abs(cf_val)
            metrics["kishore"]["net_value_added"] += cf_val

        elif vetoed_by == "jino":
            metrics["jino"]["vetoed_count"] += 1
            if cf_val >= 0:
                metrics["jino"]["saved_dollars"] += cf_val
            else:
                metrics["jino"]["missed_dollars"] += abs(cf_val)
            metrics["jino"]["net_value_added"] += cf_val

        metrics["manfred"]["shadow_pnl"] += pnl

    # Executed trades P&L
    exec_row = con.execute(
        "SELECT COALESCE(SUM(pnl), 0.0), COUNT(*) FROM trades WHERE status='closed' AND exit_ts >= ?",
        (cutoff_ts,),
    ).fetchone()
    metrics["manfred"]["executed_pnl"] = float(exec_row[0]) if exec_row else 0.0
    metrics["manfred"]["pitched_total"] = (exec_row[1] if exec_row else 0) + len(rows)

    return metrics


def generate_boss_review(
    client: GeminiDeskClient,
    con: sqlite3.Connection,
    start_equity: float,
    max_loss_pct: float = 0.05,
    model: str = "gemini-4-hydrogen",
    as_of_ts: int | None = None,
) -> tuple[BossWeeklyReview, int, int]:
    """
    Executes The Boss weekly performance review:
    1. Evaluates deterministic weekly circuit breaker.
    2. Calculates counterfactual agent value added.
    3. Calls Gemini for structured grades and directives.
    4. Persists the review to boss_reports table.

    Returns:
        (review: BossWeeklyReview, tokens_in: int, tokens_out: int)
    """
    now_t = as_of_ts or int(time.time() * 1000)
    cutoff_ts = now_t - (7 * 86_400_000)

    cb_triggered, weekly_pnl, weekly_loss_pct, cb_reason = evaluate_weekly_circuit_breaker(
        con=con,
        start_equity=start_equity,
        max_loss_pct=max_loss_pct,
        as_of_ts=now_t,
    )

    metrics = compute_counterfactual_metrics(con, cutoff_ts)

    content = f"""WEEKLY PERFORMANCE AUDIT DATA (Trailing 7 Days):
- Current Date/Time: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime(now_t / 1000))}
- Starting Baseline Equity: ${start_equity:.2f}
- Trailing 7-Day Net P&L: ${weekly_pnl:+.2f} ({weekly_loss_pct:.2%} loss)
- Max Weekly Loss Allowed: {max_loss_pct:.1%} (${max_loss_pct * start_equity:.2f})
- Circuit Breaker Tripped: {cb_triggered}
- Circuit Breaker Detail: {cb_reason}

AGENT COUNTERFACTUAL AUDIT LEDGER:
- Kishore (Risk Reviewer):
  * Total Vetoes: {metrics['kishore']['vetoed_count']}
  * Total Reductions: {metrics['kishore']['reduced_count']}
  * Loss Capital Saved: +${metrics['kishore']['saved_dollars']:.2f}
  * Missed Profit Opportunity: -${metrics['kishore']['missed_dollars']:.2f}
  * Net Value Added: ${metrics['kishore']['net_value_added']:+.2f}

- Jino (Macro/News Sentinel):
  * Total News Vetoes: {metrics['jino']['vetoed_count']}
  * Loss Capital Saved: +${metrics['jino']['saved_dollars']:.2f}
  * Missed Profit Opportunity: -${metrics['jino']['missed_dollars']:.2f}
  * Net Value Added: ${metrics['jino']['net_value_added']:+.2f}

- Manfred (Technical Pitcher):
  * Pitched Setups Total: {metrics['manfred']['pitched_total']}
  * Executed P&L: ${metrics['manfred']['executed_pnl']:+.2f}
  * Total Setups Gross P&L: ${metrics['manfred']['shadow_pnl']:+.2f}

Task:
Produce your structured BossWeeklyReview.
1. Assign performance grades (A, B, C, D, or F) and concise commentary to Manfred, Kishore, and Jino.
2. Provide an authoritative executive summary.
3. List 2-4 strategic directives for next week's trading."""

    parsed, _, _, t_in, t_out = client.generate_structured(
        model=model,
        contents=content,
        response_schema=BossWeeklyReview,
        system_instruction=BOSS_SYSTEM_PROMPT,
        thinking_level="medium",
    )

    # Enforce deterministic numbers onto the review object
    parsed.weekly_pnl = weekly_pnl
    parsed.weekly_loss_pct = weekly_loss_pct
    parsed.circuit_breaker_triggered = cb_triggered
    parsed.circuit_breaker_reason = cb_reason if cb_triggered else None

    # Persist report in database
    con.execute(
        """INSERT INTO boss_reports
           (report_ts, period_start, period_end, weekly_pnl, weekly_loss_pct,
            circuit_breaker_triggered, grades_json, boss_review_text, telegram_sent, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)""",
        (
            now_t,
            cutoff_ts,
            now_t,
            weekly_pnl,
            weekly_loss_pct,
            1 if cb_triggered else 0,
            json.dumps([g.model_dump() for g in parsed.grades]),
            parsed.executive_summary,
            time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(now_t / 1000)),
        ),
    )
    con.commit()

    return parsed, t_in, t_out


def format_boss_telegram_message(review: BossWeeklyReview) -> str:
    """Formats the Boss review for Telegram broadcast."""
    cb_status = "🚨 *CIRCUIT BREAKER TRIPPED*" if review.circuit_breaker_triggered else "✅ *RISK STATUS: NORMAL*"

    grades_text = "\n".join(
        f"• *{g.agent_name}*: Grade `{g.grade}` | Net Value Added: `${g.value_added_dollars:+.2f}`"
        for g in review.grades
    )

    directives_text = "\n".join(f"• {d}" for d in review.directives)

    msg = f"""👔 *WEEKLY TRADING DESK REVIEW — THE BOSS*
{cb_status}

📊 *Trailing 7-Day Performance:*
• Net P&L: `${review.weekly_pnl:+.2f}`
• Weekly Loss %: `{review.weekly_loss_pct:.2%}`

🎖️ *Agent Report Card:*
{grades_text}

📋 *Executive Summary:*
{review.executive_summary}

🎯 *Directives for Coming Week:*
{directives_text}"""
    return msg
