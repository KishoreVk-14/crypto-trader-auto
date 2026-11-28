"""
src/ai_desk/shadow.py
Counterfactual Shadow Trade Tracking Engine & SQLite Migrations.
Tracks signals vetoed or modified by the AI Desk and simulates their exits
using the exact same simulate_exit() engine to compute true dollar Value Added.
"""
from __future__ import annotations

import logging
import sqlite3
import time
from typing import TYPE_CHECKING
import pandas as pd

if TYPE_CHECKING:
    import paper_trader as pt

log = logging.getLogger("ai_desk.shadow")


def init_ai_desk_db(con: sqlite3.Connection) -> None:
    """
    Idempotently creates AI Trading Desk tables in SQLite:
    - desk_sessions: records multi-agent deliberation sessions and verdicts
    - desk_messages: individual agent statements, thinking traces, and citations
    - shadow_trades: counterfactual trades tracking actual market performance of vetoed/reduced setups
    - boss_reports: weekly CRO reviews, risk audits, and agent grades
    """
    cur = con.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS desk_sessions (
        session_id TEXT PRIMARY KEY,
        timestamp INTEGER NOT NULL,
        symbol TEXT NOT NULL,
        strategy TEXT NOT NULL,
        side TEXT NOT NULL,
        entry_price REAL NOT NULL,
        stop REAL NOT NULL,
        target REAL NOT NULL,
        status TEXT NOT NULL,
        manfred_verdict TEXT,
        kishore_verdict TEXT,
        jino_verdict TEXT,
        final_action TEXT NOT NULL,
        sizing_multiplier REAL NOT NULL,
        tokens_input INTEGER DEFAULT 0,
        tokens_output INTEGER DEFAULT 0,
        tokens_total INTEGER DEFAULT 0,
        created_at TEXT NOT NULL
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS desk_messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        agent_name TEXT NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        structured_json TEXT NOT NULL,
        thinking_text TEXT,
        citations_json TEXT,
        created_at INTEGER NOT NULL,
        FOREIGN KEY (session_id) REFERENCES desk_sessions(session_id)
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS shadow_trades (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        trade_id INTEGER,
        symbol TEXT NOT NULL,
        strategy TEXT NOT NULL,
        side TEXT NOT NULL,
        entry_ts INTEGER NOT NULL,
        entry_price REAL NOT NULL,
        stop REAL NOT NULL,
        target REAL NOT NULL,
        shares REAL NOT NULL,
        vetoed_by TEXT NOT NULL,
        action_taken TEXT NOT NULL,
        status TEXT NOT NULL,
        exit_ts INTEGER,
        exit_price REAL,
        exit_reason TEXT,
        pnl REAL,
        r_multiple REAL,
        counterfactual_value REAL,
        created_at INTEGER NOT NULL
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS boss_reports (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        report_ts INTEGER NOT NULL,
        period_start INTEGER NOT NULL,
        period_end INTEGER NOT NULL,
        weekly_pnl REAL NOT NULL,
        weekly_loss_pct REAL NOT NULL,
        circuit_breaker_triggered INTEGER NOT NULL,
        grades_json TEXT NOT NULL,
        boss_review_text TEXT NOT NULL,
        telegram_sent INTEGER DEFAULT 0,
        created_at TEXT NOT NULL
    );
    """)

    # Indexes for rapid lookup
    cur.execute("CREATE INDEX IF NOT EXISTS idx_desk_sessions_ts ON desk_sessions(timestamp);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_desk_messages_session ON desk_messages(session_id);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_shadow_trades_status ON shadow_trades(status);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_boss_reports_ts ON boss_reports(report_ts);")

    con.commit()


def record_shadow_trade(
    con: sqlite3.Connection,
    session_id: str,
    symbol: str,
    strategy: str,
    side: str,
    entry_ts: int,
    entry_price: float,
    stop: float,
    target: float,
    shares: float,
    vetoed_by: str,
    action_taken: str,
    trade_id: int | None = None,
) -> int:
    """
    Records a counterfactual shadow trade into shadow_trades table.
    """
    now_t = int(time.time() * 1000)
    cur = con.cursor()
    cur.execute(
        """INSERT INTO shadow_trades
           (session_id, trade_id, symbol, strategy, side, entry_ts, entry_price, stop, target,
            shares, vetoed_by, action_taken, status, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)""",
        (
            session_id,
            trade_id,
            symbol,
            strategy,
            side,
            entry_ts,
            entry_price,
            stop,
            target,
            shares,
            vetoed_by,
            action_taken,
            now_t,
        ),
    )
    con.commit()
    return cur.lastrowid


def update_shadow_trades(
    con: sqlite3.Connection,
    cfg,
    market_data: dict[str, pd.DataFrame],
    simulate_exit_fn=None,
) -> list[dict]:
    """
    Replays all open shadow trades against incoming candle data using simulate_exit().
    Calculates exact dollar Value Added when the trade hits STOP, TARGET, or MAX BARS.

    Returns:
        List of closed shadow trade summaries from this cycle.
    """
    if simulate_exit_fn is None:
        import paper_trader as pt
        simulate_exit_fn = pt.simulate_exit

    cur = con.cursor()
    rows = cur.execute(
        """SELECT id, session_id, symbol, strategy, side, entry_ts, entry_price, stop, target,
                  shares, vetoed_by, action_taken
           FROM shadow_trades
           WHERE status='open'"""
    ).fetchall()

    closed_this_cycle = []

    for r in rows:
        st_id, sess_id, sym, strat, side, entry_ts, entry_px, stop_px, target_px, shares, vetoed_by, action = r

        df = market_data.get(sym)
        if df is None or df.empty:
            continue

        # Slice candles from entry_ts
        sub_df = df[df["ts"] >= entry_ts].copy().reset_index(drop=True)
        if len(sub_df) < 2:
            continue

        trade_dict = {
            "entry_price": entry_px,
            "stop": stop_px,
            "target": target_px,
            "side": side,
            "cur_stop": stop_px,
        }

        exit_info = simulate_exit_fn(
            sub_df,
            trade_dict,
            cfg,
            as_of_ts=int(sub_df.iloc[-1]["ts"]),
        )

        if exit_info.get("closed"):
            exit_ts = int(exit_info["exit_ts"])
            exit_px = float(exit_info["exit_price"])
            exit_reason = str(exit_info["reason"])

            # Compute hypothetical P&L accounting for fees and slippage
            notional = entry_px * shares
            entry_fee = notional * (cfg.fee + cfg.slippage)
            exit_fee = (exit_px * shares) * (cfg.fee + cfg.slippage)

            if side == "LONG":
                gross_pnl = (exit_px - entry_px) * shares
            else:
                gross_pnl = (entry_px - exit_px) * shares

            net_pnl = gross_pnl - (entry_fee + exit_fee)
            risk_dollars = abs(entry_px - stop_px) * shares
            r_mult = net_pnl / risk_dollars if risk_dollars > 0 else 0.0

            # Calculate exact dollar Value Added
            # If trade was VETOED:
            # - If it lost: saving that loss is POSITIVE Value Added (+ abs(net_pnl))
            # - If it won: missing that profit is NEGATIVE Value Added (- net_pnl)
            # If trade was REDUCED (0.5x size):
            # - If it lost: saving half that loss is POSITIVE Value Added (+ 0.5 * abs(net_pnl))
            # - If it won: missing half that profit is NEGATIVE Value Added (- 0.5 * net_pnl)
            if action == "VETOED":
                if net_pnl < 0:
                    cf_val = abs(net_pnl)
                else:
                    cf_val = -net_pnl
            elif action == "REDUCED":
                if net_pnl < 0:
                    cf_val = 0.5 * abs(net_pnl)
                else:
                    cf_val = -0.5 * net_pnl
            else:
                cf_val = 0.0

            cur.execute(
                """UPDATE shadow_trades
                   SET status='closed', exit_ts=?, exit_price=?, exit_reason=?,
                       pnl=?, r_multiple=?, counterfactual_value=?
                   WHERE id=?""",
                (exit_ts, exit_px, exit_reason, net_pnl, r_mult, cf_val, st_id),
            )

            closed_this_cycle.append({
                "id": st_id,
                "session_id": sess_id,
                "symbol": sym,
                "strategy": strat,
                "side": side,
                "status": "closed",
                "pnl": net_pnl,
                "r_multiple": r_mult,
                "exit_reason": exit_reason,
                "action": action,
                "vetoed_by": vetoed_by,
                "counterfactual_value": cf_val,
            })

    if closed_this_cycle:
        con.commit()

    return closed_this_cycle
