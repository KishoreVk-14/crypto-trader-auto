"""
src/ai_desk/orchestrator.py
AI Trading Desk Orchestrator.
Coordinates the multi-agent deliberation pipeline between Manfred, Kishore, Jino, and The Boss.
Maintains atomic desk_feed.json updates with live typing indicators and manages shadow logging.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.ai_desk.client import GeminiDeskClient, AiDeskError
from src.ai_desk.schemas import (
    CandidateSignal,
    MarketContext,
    ManfredPitch,
    KishoreReview,
    JinoVerdict,
    Citation,
)
from src.ai_desk.agents import manfred, kishore, jino, boss
from src.ai_desk.shadow import record_shadow_trade

if TYPE_CHECKING:
    import paper_trader as pt

log = logging.getLogger("ai_desk.orchestrator")


def atomic_write_json(file_path: str, data: dict) -> None:
    """Atomically writes JSON to file using an interim temporary file."""
    p = Path(file_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = p.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp_path, p)


def build_desk_feed_data(con: sqlite3.Connection, active_session: dict | None = None, active_agent: str | None = None) -> dict:
    """Compiles recent desk sessions and messages for the live desk_feed.json."""
    cur = con.cursor()
    recent_sessions = []
    sess_rows = cur.execute(
        """SELECT session_id, timestamp, symbol, strategy, side, entry_price, stop, target,
                  status, manfred_verdict, kishore_verdict, jino_verdict, final_action,
                  sizing_multiplier, tokens_total, created_at
           FROM desk_sessions
           ORDER BY timestamp DESC LIMIT 10"""
    ).fetchall()

    for s in sess_rows:
        s_id = s[0]
        # Fetch messages for session
        msg_rows = cur.execute(
            """SELECT agent_name, role, content, structured_json, thinking_text, citations_json, created_at
               FROM desk_messages
               WHERE session_id=?
               ORDER BY id ASC""",
            (s_id,),
        ).fetchall()

        messages = []
        for m in msg_rows:
            citations = []
            if m[5]:
                try:
                    citations = json.loads(m[5])
                except Exception:
                    pass
            messages.append({
                "agent_name": m[0],
                "role": m[1],
                "content": m[2],
                "structured": json.loads(m[3]) if m[3] else {},
                "thinking": m[4],
                "citations": citations,
                "created_at": m[6],
            })

        recent_sessions.append({
            "session_id": s[0],
            "timestamp": s[1],
            "symbol": s[2],
            "strategy": s[3],
            "side": s[4],
            "entry_price": s[5],
            "stop": s[6],
            "target": s[7],
            "status": s[8],
            "manfred_verdict": s[9],
            "kishore_verdict": s[10],
            "jino_verdict": s[11],
            "final_action": s[12],
            "sizing_multiplier": s[13],
            "tokens_total": s[14],
            "created_at": s[15],
            "messages": messages,
        })

    return {
        "active_session": active_session,
        "active_agent": active_agent,
        "recent_sessions": recent_sessions,
        "last_updated_ts": int(time.time() * 1000),
    }


def flush_feed(con: sqlite3.Connection, feed_path: str, active_session: dict | None = None, active_agent: str | None = None) -> None:
    """Helper to atomically update docs/desk_feed.json."""
    feed_data = build_desk_feed_data(con, active_session=active_session, active_agent=active_agent)
    atomic_write_json(feed_path, feed_data)


def deliberate_candidate_signal(
    cfg,
    con: sqlite3.Connection,
    signal: CandidateSignal,
    context: MarketContext,
    indicators_summary: dict | None = None,
    client: GeminiDeskClient | None = None,
    hypothetical_shares: float = 1.0,
) -> tuple[str, float, dict]:
    """
    Main orchestration entrypoint called when a valid technical setup triggers.

    Returns:
        (action: "EXECUTE" | "REDUCE" | "VETO" | "CIRCUIT_BREAKER" | "FALLBACK",
         sizing_multiplier: float (1.0, 0.5, 0.0),
         session_info: dict)
    """
    if not cfg.ai_desk_enabled:
        return "EXECUTE", 1.0, {"status": "disabled"}

    now_t = int(time.time() * 1000)
    sess_id = f"desk_{signal.symbol.replace('/', '_')}_{signal.strategy}_{now_t}_{uuid.uuid4().hex[:6]}"
    feed_path = getattr(cfg, "desk_feed_path", "docs/desk_feed.json")

    # 1. Deterministic Python Weekly Circuit Breaker Check
    cb_triggered, weekly_pnl, weekly_loss_pct, cb_reason = boss.evaluate_weekly_circuit_breaker(
        con=con,
        start_equity=cfg.start_equity,
        max_loss_pct=getattr(cfg, "boss_max_weekly_loss_pct", 0.05),
        as_of_ts=now_t,
    )

    if cb_triggered:
        log.warning("AI Desk Circuit Breaker TRIPPED: %s", cb_reason)
        # Record circuit breaker session
        con.execute(
            """INSERT INTO desk_sessions
               (session_id, timestamp, symbol, strategy, side, entry_price, stop, target,
                status, manfred_verdict, kishore_verdict, jino_verdict, final_action,
                sizing_multiplier, tokens_input, tokens_output, tokens_total, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'circuit_breaker', 'SKIP', 'REJECT', 'VETO',
                       'CIRCUIT_BREAKER', 0.0, 0, 0, 0, ?)""",
            (
                sess_id, now_t, signal.symbol, signal.strategy, signal.side,
                signal.entry_price, signal.stop, signal.target,
                time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(now_t / 1000)),
            ),
        )
        con.commit()

        # In shadow mode or live mode, record in shadow_trades
        record_shadow_trade(
            con=con,
            session_id=sess_id,
            symbol=signal.symbol,
            strategy=signal.strategy,
            side=signal.side,
            entry_ts=signal.timestamp,
            entry_price=signal.entry_price,
            stop=signal.stop,
            target=signal.target,
            shares=hypothetical_shares,
            vetoed_by="circuit_breaker",
            action_taken="VETOED",
        )

        flush_feed(con, feed_path, active_session=None, active_agent=None)

        if cfg.ai_desk_mode == "shadow":
            log.info("AI Desk (Shadow Mode): Circuit breaker tripped, but Phase 3 live trading continues.")
            return "EXECUTE", 1.0, {"status": "circuit_breaker", "mode": "shadow"}
        return "CIRCUIT_BREAKER", 0.0, {"status": "circuit_breaker", "mode": "live", "reason": cb_reason}

    # 2. Initialize Deliberation Session
    active_sess = {
        "session_id": sess_id,
        "symbol": signal.symbol,
        "strategy": signal.strategy,
        "side": signal.side,
        "entry_price": signal.entry_price,
        "stop": signal.stop,
        "target": signal.target,
        "risk_reward": signal.risk_reward,
        "timestamp": now_t,
    }

    if client is None:
        client = GeminiDeskClient(api_key=getattr(cfg, "gemini_api_key", None))

    tot_tokens_in = 0
    tot_tokens_out = 0

    try:
        # Step A: Manfred Deliberation
        flush_feed(con, feed_path, active_session=active_sess, active_agent="Manfred (Evaluating Technical Setup...)")

        m_pitch, m_thinking, t_in, t_out = manfred.pitch_signal(
            client=client,
            signal=signal,
            indicators_summary=indicators_summary,
            model=getattr(cfg, "model_manfred", "gemini-3.5-flash-lite"),
        )
        tot_tokens_in += t_in
        tot_tokens_out += t_out

        m_content = f"**Thesis:** {m_pitch.thesis}\n\n**Observations:**\n" + "\n".join(f"- {o}" for o in m_pitch.technical_observations)
        m_content += f"\n\n**Plan:** Entry {m_pitch.entry_plan.entry:.6g} | Stop {m_pitch.entry_plan.stop:.6g} | Target {m_pitch.entry_plan.target:.6g} ({m_pitch.entry_plan.risk_reward:.2f}R)"

        con.execute(
            """INSERT INTO desk_messages
               (session_id, agent_name, role, content, structured_json, thinking_text, created_at)
               VALUES (?, 'Manfred', 'Technical Setup Pitcher', ?, ?, ?, ?)""",
            (sess_id, m_content, json.dumps(m_pitch.model_dump()), m_thinking, int(time.time() * 1000)),
        )
        con.commit()

        # Step B: Kishore Risk Audit
        flush_feed(con, feed_path, active_session=active_sess, active_agent="Kishore (Auditing Volatility & Regime Risk...)")

        k_review, k_thinking, t_in, t_out = kishore.review_pitch(
            client=client,
            signal=signal,
            pitch=m_pitch,
            context=context,
            model=getattr(cfg, "model_kishore", "gemini-3.5-flash-lite"),
        )
        tot_tokens_in += t_in
        tot_tokens_out += t_out

        k_content = f"**Verdict:** `{k_review.verdict}` (Sizing: {k_review.sizing_multiplier}x)\n\n**Critique:** {k_review.critique}"
        if k_review.risk_flags:
            k_content += "\n\n**Risk Flags:**\n" + "\n".join(f"- {rf}" for rf in k_review.risk_flags)
        k_content += f"\n\n**Recommendation:** {k_review.recommended_action}"

        con.execute(
            """INSERT INTO desk_messages
               (session_id, agent_name, role, content, structured_json, thinking_text, created_at)
               VALUES (?, 'Kishore', 'Quantitative Risk Reviewer', ?, ?, ?, ?)""",
            (sess_id, k_content, json.dumps(k_review.model_dump()), k_thinking, int(time.time() * 1000)),
        )
        con.commit()

        # Step C: Jino Catalyst & Breaking News Check
        flush_feed(con, feed_path, active_session=active_sess, active_agent="Jino (Scanning Breaking News & Catalysts...)")

        j_verdict, j_thinking, citations, t_in, t_out = jino.evaluate_catalysts(
            client=client,
            signal=signal,
            pitch=m_pitch,
            kishore_review=k_review,
            model=getattr(cfg, "model_jino", "gemini-4-hydrogen"),
        )
        tot_tokens_in += t_in
        tot_tokens_out += t_out

        j_content = f"**Verdict:** `{j_verdict.verdict}` (Sentiment: {j_verdict.sentiment})\n\n**Catalyst Summary:** {j_verdict.catalyst_summary}"
        if j_verdict.veto_reason:
            j_content += f"\n\n**Veto Reason:** {j_verdict.veto_reason}"
        if citations:
            j_content += "\n\n**Grounding Sources:**\n" + "\n".join(
                f"- [{c.title}]({c.url}): _{c.snippet}_" if c.snippet else f"- [{c.title}]({c.url})"
                for c in citations
            )

        citations_json = json.dumps([c.model_dump() for c in citations]) if citations else None
        con.execute(
            """INSERT INTO desk_messages
               (session_id, agent_name, role, content, structured_json, thinking_text, citations_json, created_at)
               VALUES (?, 'Jino', 'Macro & Catalyst Sentinel', ?, ?, ?, ?, ?)""",
            (sess_id, j_content, json.dumps(j_verdict.model_dump()), j_thinking, citations_json, int(time.time() * 1000)),
        )
        con.commit()

        # Step D: Consensus Resolution
        if j_verdict.verdict == "VETO":
            final_action = "VETO"
            sizing_mult = 0.0
            vetoed_by = "jino"
        elif k_review.verdict == "REJECT":
            final_action = "VETO"
            sizing_mult = 0.0
            vetoed_by = "kishore"
        elif k_review.verdict == "REDUCE":
            final_action = "REDUCE"
            sizing_mult = 0.5
            vetoed_by = "kishore"
        else:
            final_action = "EXECUTE"
            sizing_mult = 1.0
            vetoed_by = "none"

        con.execute(
            """INSERT INTO desk_sessions
               (session_id, timestamp, symbol, strategy, side, entry_price, stop, target,
                status, manfred_verdict, kishore_verdict, jino_verdict, final_action,
                sizing_multiplier, tokens_input, tokens_output, tokens_total, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'completed', ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                sess_id, now_t, signal.symbol, signal.strategy, signal.side,
                signal.entry_price, signal.stop, signal.target,
                m_pitch.pitch_verdict, k_review.verdict, j_verdict.verdict,
                final_action, sizing_mult, tot_tokens_in, tot_tokens_out, tot_tokens_in + tot_tokens_out,
                time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(now_t / 1000)),
            ),
        )
        con.commit()

        # Step E: Shadow Tracking Ledger
        # Always record in shadow_trades when action is VETOED, REDUCED, or in shadow mode
        action_type = "VETOED" if final_action == "VETO" else ("REDUCED" if final_action == "REDUCE" else "EXECUTED")
        if action_type in ("VETOED", "REDUCED") or cfg.ai_desk_mode == "shadow":
            record_shadow_trade(
                con=con,
                session_id=sess_id,
                symbol=signal.symbol,
                strategy=signal.strategy,
                side=signal.side,
                entry_ts=signal.timestamp,
                entry_price=signal.entry_price,
                stop=signal.stop,
                target=signal.target,
                shares=hypothetical_shares,
                vetoed_by=vetoed_by,
                action_taken=action_type,
            )

        # Clear typing indicator and flush final session
        flush_feed(con, feed_path, active_session=None, active_agent=None)

        session_res = {
            "session_id": sess_id,
            "final_action": final_action,
            "sizing_multiplier": sizing_mult,
            "manfred_verdict": m_pitch.pitch_verdict,
            "kishore_verdict": k_review.verdict,
            "jino_verdict": j_verdict.verdict,
            "mode": cfg.ai_desk_mode,
        }

        # In shadow mode, Phase 3 live trading continues at 1.0x sizing
        if cfg.ai_desk_mode == "shadow":
            log.info("AI Desk (Shadow Mode): Consensus was %s (sizing %.1fx); Phase 3 live execution unaffected.",
                     final_action, sizing_mult)
            return "EXECUTE", 1.0, session_res

        return final_action, sizing_mult, session_res

    except Exception as e:
        log.error("AI Desk deliberation failed: %s", e)
        # Handle fallback if fail-open is enabled
        if getattr(cfg, "ai_fail_open", True):
            log.warning("AI Desk FAIL-OPEN activated: proceeding with technical signal execution.")
            con.execute(
                """INSERT INTO desk_sessions
                   (session_id, timestamp, symbol, strategy, side, entry_price, stop, target,
                    status, manfred_verdict, kishore_verdict, jino_verdict, final_action,
                    sizing_multiplier, tokens_input, tokens_output, tokens_total, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'fallback', 'ERROR', 'ERROR', 'ERROR',
                           'FALLBACK_EXECUTE', 1.0, ?, ?, ?, ?)""",
                (
                    sess_id, now_t, signal.symbol, signal.strategy, signal.side,
                    signal.entry_price, signal.stop, signal.target,
                    tot_tokens_in, tot_tokens_out, tot_tokens_in + tot_tokens_out,
                    time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(now_t / 1000)),
                ),
            )
            con.commit()
            flush_feed(con, feed_path, active_session=None, active_agent=None)
            return "FALLBACK_EXECUTE", 1.0, {"status": "fallback", "error": str(e)}

        con.execute(
            """INSERT INTO desk_sessions
               (session_id, timestamp, symbol, strategy, side, entry_price, stop, target,
                status, manfred_verdict, kishore_verdict, jino_verdict, final_action,
                sizing_multiplier, tokens_input, tokens_output, tokens_total, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'error', 'ERROR', 'ERROR', 'ERROR',
                       'ERROR_BLOCKED', 0.0, ?, ?, ?, ?)""",
            (
                sess_id, now_t, signal.symbol, signal.strategy, signal.side,
                signal.entry_price, signal.stop, signal.target,
                tot_tokens_in, tot_tokens_out, tot_tokens_in + tot_tokens_out,
                time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(now_t / 1000)),
            ),
        )
        con.commit()
        flush_feed(con, feed_path, active_session=None, active_agent=None)
        return "ERROR_BLOCKED", 0.0, {"status": "error", "error": str(e)}
