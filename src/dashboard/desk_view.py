"""
src/dashboard/desk_view.py
Generates the dedicated Live AI Trading Desk War Room (/desk.html).
Features shared top navigation, real-time 3-second streaming feed polling,
live agent typing indicators, Boss weekly circuit breaker gauge, and counterfactual shadow ledger.
"""
from __future__ import annotations

import html
import json
import logging
import sqlite3
import time
from pathlib import Path

from src.ai_desk.agents import boss

log = logging.getLogger("dashboard.desk_view")

DESK_CSS = """
:root {
  --bg: #0b1020;
  --card: #131a2e;
  --card-sub: #1a2340;
  --fg: #e6e9f2;
  --mut: #8b97b1;
  --line: #232c47;
  --ok: #34d399;
  --bad: #f87171;
  --warn: #fbbf24;
  --info: #60a5fa;
  --purple: #c084fc;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--fg);
  font: 14px/1.6 system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
}
main {
  max-width: 1440px;
  margin: auto;
  padding: 24px 20px 60px;
}
a { color: var(--info); text-decoration: none; }
a:hover { text-decoration: underline; }

/* Top Navigation Bar */
.top-nav {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 12px 20px;
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 14px;
  margin-bottom: 24px;
}
.nav-brand {
  display: flex;
  align-items: center;
  gap: 12px;
  font-size: 18px;
  font-weight: 700;
}
.nav-links {
  display: flex;
  gap: 10px;
}
.nav-btn {
  padding: 8px 16px;
  border-radius: 8px;
  font-weight: 600;
  font-size: 13px;
  color: var(--mut);
  background: transparent;
  border: 1px solid transparent;
  transition: all 0.15s ease;
}
.nav-btn:hover {
  background: var(--card-sub);
  color: var(--fg);
  text-decoration: none;
}
.nav-btn.active {
  background: var(--info);
  color: #fff;
}
.mode-badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 12px;
  border-radius: 99px;
  font-size: 12px;
  font-weight: 700;
  text-transform: uppercase;
}
.mode-shadow { background: #3b2d54; color: #d8b4fe; border: 1px solid #6b21a8; }
.mode-live { background: #064e3b; color: #6ee7b7; border: 1px solid #059669; }

/* Grid Layout */
.desk-grid {
  display: grid;
  grid-template-columns: 1fr 380px;
  gap: 20px;
}
@media (max-width: 1024px) {
  .desk-grid { grid-template-columns: 1fr; }
}

/* Cards */
.card {
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 20px;
  margin-bottom: 20px;
}
.card h2 { margin: 0 0 6px; font-size: 18px; }
.card p.sub { margin: 0 0 16px; color: var(--mut); font-size: 13px; }

/* Agent Message Bubble */
.agent-thread {
  display: flex;
  flex-direction: column;
  gap: 16px;
  margin-top: 16px;
}
.agent-bubble {
  background: var(--card-sub);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 16px;
  position: relative;
}
.agent-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 10px;
}
.agent-profile {
  display: flex;
  align-items: center;
  gap: 10px;
}
.agent-avatar {
  width: 32px;
  height: 32px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 14px;
  font-weight: bold;
}
.avatar-manfred { background: #2563eb; color: #fff; }
.avatar-kishore { background: #d97706; color: #fff; }
.avatar-jino { background: #059669; color: #fff; }
.avatar-boss { background: #7c3aed; color: #fff; }
.agent-name { font-weight: 700; font-size: 14px; }
.agent-role { color: var(--mut); font-size: 12px; }

.bubble-content {
  font-size: 13.5px;
  line-height: 1.6;
  white-space: pre-wrap;
}

/* Typing Indicator */
.typing-box {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 14px 18px;
  background: #1e1b4b;
  border: 1px solid #4338ca;
  border-radius: 10px;
  color: #c7d2fe;
  font-size: 13px;
  font-weight: 600;
  margin-top: 14px;
}
.typing-dots {
  display: inline-flex;
  gap: 4px;
}
.typing-dots span {
  width: 6px;
  height: 6px;
  background: #a5b4fc;
  border-radius: 50%;
  animation: pulse 1.4s infinite ease-in-out both;
}
.typing-dots span:nth-child(1) { animation-delay: -0.32s; }
.typing-dots span:nth-child(2) { animation-delay: -0.16s; }
@keyframes pulse {
  0%, 80%, 100% { transform: scale(0); opacity: 0.3; }
  40% { transform: scale(1); opacity: 1; }
}

/* Decision Verdict Banner */
.verdict-banner {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 16px 20px;
  border-radius: 12px;
  margin-top: 16px;
  font-weight: 700;
}
.verdict-execute { background: #064e3b; border: 1px solid #059669; color: #34d399; }
.verdict-reduce { background: #451a03; border: 1px solid #d97706; color: #fbbf24; }
.verdict-veto { background: #450a0a; border: 1px solid #dc2626; color: #f87171; }

/* Circuit Breaker Gauge */
.cb-box {
  background: var(--card-sub);
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 14px;
  margin-bottom: 14px;
}
.cb-status {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 8px;
}
.cb-bar {
  height: 8px;
  background: var(--line);
  border-radius: 4px;
  overflow: hidden;
}
.cb-fill {
  height: 100%;
  background: var(--ok);
  transition: width 0.3s;
}
.cb-fill.warn { background: var(--warn); }
.cb-fill.bad { background: var(--bad); }

/* Table styling */
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}
th, td {
  padding: 10px 12px;
  text-align: left;
  border-bottom: 1px solid var(--line);
}
th { color: var(--mut); font-weight: 600; font-size: 12px; }
.up { color: var(--ok); font-weight: 600; }
.down { color: var(--bad); font-weight: 600; }
.chip {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 6px;
  font-size: 11px;
  font-weight: 700;
}
.chip.ok { background: #064e3b; color: #34d399; }
.chip.warn { background: #451a03; color: #fbbf24; }
.chip.bad { background: #450a0a; color: #f87171; }
.chip.mut { background: var(--card-sub); color: var(--mut); }
"""

DESK_JS = """
// 3-Second Live Streaming Poll for AI Desk War Room
let lastSessionId = null;

async function pollDeskFeed() {
  try {
    const res = await fetch('desk_feed.json?_=' + Date.now());
    if (!res.ok) return;
    const data = await res.json();
    renderLiveFeed(data);
  } catch (err) {
    console.debug('Desk feed poll:', err);
  }
}

function renderLiveFeed(data) {
  const container = document.getElementById('live-deliberation-container');
  const typingIndicator = document.getElementById('typing-indicator');
  const typingAgentText = document.getElementById('typing-agent-name');

  // Handle Typing Indicator
  if (data.active_agent) {
    typingIndicator.style.display = 'flex';
    typingAgentText.textContent = data.active_agent;
  } else {
    typingIndicator.style.display = 'none';
  }

  // If recent sessions exist, render the latest
  if (data.recent_sessions && data.recent_sessions.length > 0) {
    const latest = data.recent_sessions[0];
    const threadBox = document.getElementById('active-thread');

    if (threadBox && (lastSessionId !== latest.session_id || latest.messages.length !== threadBox.children.length)) {
      lastSessionId = latest.session_id;

      let html = '';
      latest.messages.forEach(m => {
        let avatarClass = 'avatar-manfred';
        let initial = 'M';
        if (m.agent_name === 'Kishore') { avatarClass = 'avatar-kishore'; initial = 'K'; }
        else if (m.agent_name === 'Jino') { avatarClass = 'avatar-jino'; initial = 'J'; }
        else if (m.agent_name === 'The Boss') { avatarClass = 'avatar-boss'; initial = 'B'; }

        let citationsHtml = '';
        if (m.citations && m.citations.length > 0) {
          citationsHtml = '<div style="margin-top:10px;padding-top:8px;border-top:1px solid var(--line);font-size:12px;"><b>Sources:</b><ul style="margin:4px 0;padding-left:20px;">' +
            m.citations.map(c => `<li><a href="${c.url}" target="_blank">${c.title}</a>${c.snippet ? ': <i>' + c.snippet + '</i>' : ''}</li>`).join('') +
            '</ul></div>';
        }

        html += `
          <div class="agent-bubble">
            <div class="agent-head">
              <div class="agent-profile">
                <div class="agent-avatar ${avatarClass}">${initial}</div>
                <div>
                  <div class="agent-name">${m.agent_name}</div>
                  <div class="agent-role">${m.role}</div>
                </div>
              </div>
              <span class="chip mut">${new Date(m.created_at).toLocaleTimeString()}</span>
            </div>
            <div class="bubble-content">${formatMarkdown(m.content)}</div>
            ${citationsHtml}
          </div>
        `;
      });

      // Append Final Consensus Verdict Banner if completed
      if (latest.status === 'completed' || latest.status === 'circuit_breaker') {
        let vClass = 'verdict-execute';
        if (latest.final_action === 'VETO' || latest.final_action === 'CIRCUIT_BREAKER') vClass = 'verdict-veto';
        else if (latest.final_action === 'REDUCE') vClass = 'verdict-reduce';

        html += `
          <div class="verdict-banner ${vClass}">
            <div>
              <span style="font-size:16px;">FINAL CONSENSUS: ${latest.final_action}</span>
              <div style="font-size:12px;font-weight:normal;opacity:0.9;">Position Sizing: ${latest.sizing_multiplier}x | Tokens: ${latest.tokens_total || 0}</div>
            </div>
            <span class="chip ${vClass === 'verdict-execute' ? 'ok' : (vClass === 'verdict-reduce' ? 'warn' : 'bad')}">${latest.final_action}</span>
          </div>
        `;
      }

      threadBox.innerHTML = html;

      // Update current session header
      const headerBox = document.getElementById('current-session-header');
      if (headerBox) {
        headerBox.innerHTML = `
          <b>${latest.symbol}</b> &middot; <span class="chip ${latest.side === 'LONG' ? 'ok' : 'bad'}">${latest.side}</span>
          &middot; Strategy: <i>${latest.strategy}</i> &middot; Entry: <b>${latest.entry_price}</b> &middot; Stop: <b>${latest.stop}</b> &middot; Target: <b>${latest.target}</b>
        `;
      }
    }
  }
}

function formatMarkdown(text) {
  if (!text) return '';
  return text
    .replace(/\\*\\*(.*?)\\*\\*/g, '<b>$1</b>')
    .replace(/\\*(.*?)\\*/g, '<i>$1</i>')
    .replace(/`(.*?)`/g, '<code style="background:var(--bg);padding:2px 6px;border-radius:4px;">$1</code>')
    .replace(/\\[(.*?)\\]\\((.*?)\\)/g, '<a href="$2" target="_blank">$1</a>');
}

setInterval(pollDeskFeed, 3000);
document.addEventListener('DOMContentLoaded', pollDeskFeed);
"""


def render_desk_page(cfg_or_con, con_or_cfg=None) -> str:
    """
    Renders the complete dedicated /desk.html AI Trading Desk War Room.
    Supports either (cfg, con) or (con, cfg).
    """
    if isinstance(cfg_or_con, sqlite3.Connection):
        con = cfg_or_con
        cfg = con_or_cfg
    else:
        cfg = cfg_or_con
        con = con_or_cfg
    now_t = int(time.time() * 1000)
    cutoff_ts = now_t - (7 * 86_400_000)

    # 1. Weekly Circuit Breaker Info
    cb_triggered, weekly_pnl, weekly_loss_pct, cb_reason = boss.evaluate_weekly_circuit_breaker(
        con=con,
        start_equity=cfg.start_equity,
        max_loss_pct=getattr(cfg, "boss_max_weekly_loss_pct", 0.05),
        as_of_ts=now_t,
    )

    cb_pct_used = min(100.0, max(0.0, (weekly_loss_pct / getattr(cfg, "boss_max_weekly_loss_pct", 0.05)) * 100.0))
    cb_bar_class = "bad" if cb_triggered else ("warn" if cb_pct_used > 50 else "ok")

    # 2. Latest Boss Report
    boss_row = con.execute(
        """SELECT report_ts, weekly_pnl, weekly_loss_pct, circuit_breaker_triggered,
                  grades_json, boss_review_text
           FROM boss_reports
           ORDER BY report_ts DESC LIMIT 1"""
    ).fetchone()

    grades_html = ""
    boss_summary_html = "<p class='sub mut'>No weekly review published yet. Run <code>python paper_trader.py boss_review</code> to generate.</p>"
    if boss_row:
        try:
            grades = json.loads(boss_row[4])
            grades_html = "".join(
                f"<div style='display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid var(--line);'>"
                f"<span><b>{g['agent_name']}</b> <small class='mut'>({g.get('commentary', '')[:40]}...)</small></span>"
                f"<span><span class='chip { 'ok' if g['grade'] in ('A','B') else 'warn' }'>Grade {g['grade']}</span> "
                f"<b class='{'up' if g['value_added_dollars']>=0 else 'down'}'>${g['value_added_dollars']:+.2f}</b></span></div>"
                for g in grades
            )
            boss_summary_html = f"<div class='bubble-content' style='font-size:12.5px;background:var(--card-sub);padding:10px;border-radius:8px;'>{html.escape(boss_row[5])}</div>"
        except Exception:
            pass

    # 3. Counterfactual Shadow Trades Ledger
    shadow_rows = con.execute(
        """SELECT symbol, strategy, side, entry_price, vetoed_by, action_taken, status, exit_reason, pnl, counterfactual_value
           FROM shadow_trades
           ORDER BY id DESC LIMIT 15"""
    ).fetchall()

    st_table_rows = []
    tot_value_added = 0.0
    for s in shadow_rows:
        sym, strat, side, entry_px, vetoed_by, action, status, exit_reason, pnl, cf_val = s
        cf_val = cf_val or 0.0
        tot_value_added += cf_val

        pnl_disp = f"${pnl:+.2f}" if pnl is not None else "<span class='mut'>open</span>"
        val_disp = f"<b class='{'up' if cf_val >= 0 else 'down'}'>${cf_val:+.2f}</b>" if status == "closed" else "<span class='mut'>evaluating</span>"
        status_disp = f"<span class='chip { 'ok' if status == 'closed' else 'warn' }'>{status}</span>"
        act_chip = f"<span class='chip { 'bad' if action=='VETOED' else 'warn' }'>{action}</span>"

        st_table_rows.append(
            f"<tr><td><b>{sym}</b></td><td>{strat}</td>"
            f"<td><span class='chip { 'ok' if side=='LONG' else 'bad' }'>{side}</span></td>"
            f"<td>{entry_px:.5g}</td><td>{act_chip} <small class='mut'>({vetoed_by})</small></td>"
            f"<td>{status_disp}</td><td>{exit_reason or '-'}</td><td>{pnl_disp}</td><td>{val_disp}</td></tr>"
        )

    st_table_html = (
        "<table><tr><th>Asset</th><th>Strategy</th><th>Side</th><th>Entry</th>"
        "<th>Action</th><th>Status</th><th>Exit</th><th>Hypothetical P&L</th><th>Value Added</th></tr>"
        + ("".join(st_table_rows) or "<tr><td colspan='9' class='mut'>No shadow trades logged yet.</td></tr>")
        + "</table>"
    )

    mode_badge = (
        '<span class="mode-badge mode-shadow">SHADOW MODE (OBSERVING)</span>'
        if getattr(cfg, "ai_desk_mode", "shadow") == "shadow"
        else '<span class="mode-badge mode-live">LIVE EXECUTION</span>'
    )

    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>AI Trading Desk &middot; Live War Room</title>
  <style>{DESK_CSS}</style>
</head>
<body>
<main>
  <!-- Shared Top Navigation -->
  <nav class="top-nav">
    <div class="nav-brand">
      <span>🏛️ Gemini AI Trading Desk</span>
      {mode_badge}
    </div>
    <div class="nav-links">
      <a href="index.html" class="nav-btn">Trading Journal</a>
      <a href="desk.html" class="nav-btn active">AI War Room</a>
    </div>
  </nav>

  <div class="desk-grid">
    <!-- Left Column: Live Deliberation Stream -->
    <section>
      <div class="card" id="live-deliberation-container">
        <h2>Live Trade Deliberation</h2>
        <p class="sub" id="current-session-header">Waiting for incoming technical signal from Phase 3 scanner...</p>

        <!-- Typing Indicator -->
        <div id="typing-indicator" class="typing-box" style="display:none;">
          <div class="typing-dots"><span></span><span></span><span></span></div>
          <span id="typing-agent-name">Agent is deliberating...</span>
        </div>

        <!-- Conversation Thread -->
        <div id="active-thread" class="agent-thread">
          <div class="card-sub" style="padding:30px 20px;text-align:center;color:var(--mut);">
            No active trade debate in progress. The desk will awaken automatically when an automated breakout, regime-switch, or short-pullback technical signal triggers.
          </div>
        </div>
      </div>

      <!-- Counterfactual Shadow Ledger -->
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <div>
            <h2>Counterfactual Shadow Ledger</h2>
            <p class="sub">Auditing every vetoed setup against actual market exits to quantify dollar value added.</p>
          </div>
          <div style="text-align:right;">
            <span class="mut" style="font-size:12px;">Total Value Added</span>
            <div style="font-size:18px;font-weight:700;" class="{'up' if tot_value_added>=0 else 'down'}">${tot_value_added:+.2f}</div>
          </div>
        </div>
        <div style="overflow-x:auto;">
          {st_table_html}
        </div>
      </div>
    </section>

    <!-- Right Column: Boss CRO & Agent Report Card -->
    <aside>
      <!-- Boss Weekly Circuit Breaker -->
      <div class="card">
        <h2>Weekly Circuit Breaker</h2>
        <p class="sub">Deterministic pure-Python 5% weekly drawdown governor.</p>
        <div class="cb-box">
          <div class="cb-status">
            <span>Risk Status:</span>
            <span class="chip {'bad' if cb_triggered else 'ok'}">{'TRIPPED (HALT)' if cb_triggered else 'NORMAL'}</span>
          </div>
          <div style="font-size:12px;margin-bottom:6px;color:var(--mut);">
            Weekly Loss: <b>{weekly_loss_pct:.2%}</b> / Max Allowed: <b>{getattr(cfg, 'boss_max_weekly_loss_pct', 0.05):.1%}</b>
          </div>
          <div class="cb-bar">
            <div class="cb-fill {cb_bar_class}" style="width: {cb_pct_used:.1f}%;"></div>
          </div>
          <p style="font-size:11.5px;color:var(--mut);margin:8px 0 0;">{cb_reason}</p>
        </div>
      </div>

      <!-- Agent Report Card -->
      <div class="card">
        <h2>Agent Scorecard</h2>
        <p class="sub">Performance audited by The Boss based on shadow Value Added.</p>
        <div style="margin-bottom:14px;">
          {grades_html or "<p class='mut' style='font-size:12px;'>No active grades yet.</p>"}
        </div>
        <h3>The Boss Directives</h3>
        {boss_summary_html}
      </div>

      <!-- Agent Profile Summary -->
      <div class="card">
        <h2>Trading Desk Roster</h2>
        <ul style="list-style:none;padding:0;margin:0;font-size:12.5px;">
          <li style="margin-bottom:10px;">
            <b>Manfred</b> <span class="chip ok">Technical Pitcher</span><br>
            <span class="mut">Model: gemini-3.5-flash-lite &middot; Minimal thinking</span>
          </li>
          <li style="margin-bottom:10px;">
            <b>Kishore</b> <span class="chip warn">Quantitative Risk</span><br>
            <span class="mut">Model: gemini-3.5-flash-lite &middot; Low thinking</span>
          </li>
          <li style="margin-bottom:10px;">
            <b>Jino</b> <span class="chip info">Macro / News Sentinel</span><br>
            <span class="mut">Model: gemini-4-hydrogen &middot; Google Search Grounding</span>
          </li>
          <li>
            <b>The Boss</b> <span class="chip bad">Chief Risk Officer</span><br>
            <span class="mut">Model: gemini-4-hydrogen &middot; Weekly audit &amp; circuit breaker</span>
          </li>
        </ul>
      </div>
    </aside>
  </div>
</main>
<script>{DESK_JS}</script>
</body>
</html>
"""
    return page


def write_desk_report(cfg_or_con, con_or_cfg=None, report_path: str | None = None) -> None:
    """Writes docs/desk.html to disk."""
    if isinstance(cfg_or_con, sqlite3.Connection):
        con = cfg_or_con
        cfg = con_or_cfg
    else:
        cfg = cfg_or_con
        con = con_or_cfg
    path = report_path or getattr(cfg, "desk_report_path", "docs/desk.html")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    page = render_desk_page(cfg, con)
    p.write_text(page, encoding="utf-8")
