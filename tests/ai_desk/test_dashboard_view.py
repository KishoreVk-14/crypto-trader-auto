"""
tests/ai_desk/test_dashboard_view.py
Unit tests for the AI Desk War Room dashboard (/desk.html) and shared navigation.
"""
from __future__ import annotations

import os
import sqlite3
import tempfile
import time
import unittest
from types import SimpleNamespace

from src.ai_desk.shadow import init_ai_desk_db, record_shadow_trade
from src.dashboard.desk_view import render_desk_page, write_desk_report


class TestDashboardView(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.report_path = os.path.join(self.tmp_dir.name, "desk.html")
        self.feed_path = os.path.join(self.tmp_dir.name, "desk_feed.json")

        self.con = sqlite3.connect(":memory:")
        init_ai_desk_db(self.con)
        self.con.execute("""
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
        self.con.execute("""
            CREATE TABLE market_candles (
                symbol TEXT,
                ts INTEGER,
                close REAL
            )
        """)

        self.cfg = SimpleNamespace(
            ai_desk_enabled=True,
            ai_desk_mode="shadow",
            start_equity=1000.0,
            boss_max_weekly_loss_pct=0.05,
            desk_report_path=self.report_path,
            desk_feed_path=self.feed_path,
        )

    def tearDown(self):
        self.con.close()
        self.tmp_dir.cleanup()

    def test_render_desk_page_structure(self):
        # Insert a sample session
        now_t = int(time.time() * 1000)
        self.con.execute(
            """INSERT INTO desk_sessions
               (session_id, timestamp, symbol, strategy, side, entry_price, stop, target,
                status, manfred_verdict, kishore_verdict, jino_verdict, final_action,
                sizing_multiplier, tokens_input, tokens_output, tokens_total, created_at)
               VALUES ('sess_1', ?, 'ETH/USDT', 'breakout', 'LONG', 2500, 2400, 2750,
                       'completed', 'PITCH', 'APPROVE', 'EXECUTE', 'EXECUTE', 1.0, 300, 100, 400, '2026-11-22')""",
            (now_t,),
        )
        self.con.execute(
            """INSERT INTO desk_messages
               (session_id, agent_name, role, content, structured_json, thinking_text, created_at)
               VALUES ('sess_1', 'Manfred', 'Technical Pitcher', 'ETH Breakout pitch', '{}', 'Thinking...', ?)""",
            (now_t,),
        )
        self.con.commit()

        html_out = render_desk_page(self.con, self.cfg)

        # Assertions on HTML contents
        self.assertIn("AI Trading Desk", html_out)
        self.assertIn("Trading Journal", html_out)  # Link to index.html
        self.assertIn("AI War Room", html_out)      # Active page button
        self.assertIn("SHADOW MODE", html_out)
        self.assertIn("Manfred", html_out)
        self.assertIn("Kishore", html_out)
        self.assertIn("Jino", html_out)
        self.assertIn("The Boss", html_out)
        self.assertIn("Counterfactual Shadow Ledger", html_out)
        self.assertIn("setInterval(pollDeskFeed, 3000)", html_out)  # 3-second streaming poll
        self.assertIn("typing-indicator", html_out)

    def test_write_desk_report_creates_file(self):
        write_desk_report(self.con, self.cfg, report_path=self.report_path)
        self.assertTrue(os.path.exists(self.report_path))
        with open(self.report_path, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("<!doctype html>", content)
        self.assertIn("AI Trading Desk", content)

    def test_render_with_shadow_trades_and_boss_report(self):
        # Insert shadow trade
        record_shadow_trade(
            con=self.con,
            session_id="s1",
            symbol="SOL/USDT",
            strategy="breakout",
            side="LONG",
            entry_ts=1000,
            entry_price=150.0,
            stop=140.0,
            target=175.0,
            shares=1.0,
            vetoed_by="kishore",
            action_taken="VETOED",
        )
        # Close shadow trade with saved loss
        self.con.execute(
            "UPDATE shadow_trades SET status='closed', exit_price=140.0, pnl=-10.5, counterfactual_value=10.5 WHERE id=1"
        )

        # Insert boss report
        now_t = int(time.time() * 1000)
        self.con.execute(
            """INSERT INTO boss_reports
               (report_ts, period_start, period_end, weekly_pnl, weekly_loss_pct,
                circuit_breaker_triggered, grades_json, boss_review_text, created_at)
               VALUES (?, ?, ?, 55.0, 0.0, 0, '[]', 'Strong performance across desks.', '2026-11-22')""",
            (now_t, now_t - 7 * 86400000, now_t),
        )
        self.con.commit()

        html_out = render_desk_page(self.con, self.cfg)
        self.assertIn("$+10.50", html_out)
        self.assertIn("SOL/USDT", html_out)
        self.assertIn("Strong performance across desks.", html_out)


if __name__ == "__main__":
    unittest.main()
