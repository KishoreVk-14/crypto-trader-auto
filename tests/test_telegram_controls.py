"""
tests/test_telegram_controls.py
Unit tests covering Phase 2D Telegram interactive controls:
1. Strict authorization (TELEGRAM_CHAT_ID / TELEGRAM_AUTHORIZED_USERS).
2. /status command reporting.
3. /pnl performance statistics and per-strategy breakdown.
4. /closeall two-step confirmation (initial warning, confirm, cancel, timeout).
5. SQLite event logging for authorized and unauthorized interactions.
6. Updates polling and dispatch loop.
"""
import json
import sqlite3
import time
import unittest
from unittest.mock import patch, MagicMock
from types import SimpleNamespace

import paper_trader as pt


class TelegramControlsTests(unittest.TestCase):
    def setUp(self):
        self.cfg = pt.Config(
            exchange="okx",
            symbols=("BTC/USDT", "ETH/USDT"),
            timeframe="1h",
            start_equity=1000.0,
            risk_pct=0.01,
            max_pos_pct=0.20,
            fee=0.001,
            slippage=0.0005,
            telegram_token="TEST_BOT_TOKEN",
            telegram_chat_id="12345678",
            telegram_authorized_users="99887766",
            strategies_enabled="breakout,trend,regime_switch,short_pullback"
        )
        self.con = pt.connect(":memory:")

    def tearDown(self):
        pt._PENDING_CONFIRMATIONS.clear()
        self.con.close()

    def _insert_mock_trade(self, con, symbol="BTC/USDT", side="LONG", strategy="breakout",
                           status="OPEN", entry_price=68000.0, stop=66000.0, cur_stop=66000.0,
                           target=73000.0, qty=0.1, notional=6800.0, pnl=None, outcome=None,
                           exit_ts=None, exit_price=None, exit_reason=None, timeframe="1h"):
        con.execute(
            """INSERT INTO trades (strategy, symbol, timeframe, side, signal_ts, entry_ts, entry_price, stop, cur_stop,
               target, qty, notional, risk_amt, entry_fee, exit_ts, exit_price, exit_reason, outcome, pnl,
               r_multiple, bars_held, status)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (strategy, symbol, timeframe, side, 1000, 1060, entry_price, stop, cur_stop,
             target, qty, notional, 20.0, entry_price * qty * 0.001,
             exit_ts, exit_price, exit_reason, outcome, pnl, (pnl / 20.0) if pnl else None, 5, status)
        )
        con.commit()

    def test_authorization_checks(self):
        # 1. Matching chat_id -> authorized
        self.assertTrue(pt.is_telegram_authorized("12345678", None, self.cfg))
        self.assertTrue(pt.is_telegram_authorized(12345678, 1111, self.cfg))

        # 2. Matching user_id -> authorized
        self.assertTrue(pt.is_telegram_authorized("999999", "99887766", self.cfg))
        self.assertTrue(pt.is_telegram_authorized(999999, 99887766, self.cfg))

        # 3. Mismatched chat_id and user_id -> unauthorized
        self.assertFalse(pt.is_telegram_authorized("555555", "444444", self.cfg))
        self.assertFalse(pt.is_telegram_authorized(555555, None, self.cfg))

        # 4. Fail-closed if no authorized chat or users configured
        cfg_empty = pt.replace(self.cfg, telegram_chat_id="", telegram_authorized_users="")
        self.assertFalse(pt.is_telegram_authorized("12345678", None, cfg_empty))

    def test_unauthorized_command_blocked_and_logged(self):
        response = pt.handle_telegram_command("/status", chat_id="999999", user_id="444444",
                                              cfg=self.cfg, con=self.con)
        self.assertIn("⛔ Unauthorized", response)

        # Check SQLite event logging
        event = self.con.execute(
            "SELECT kind, text FROM events WHERE kind='telegram_unauthorized'"
        ).fetchone()
        self.assertIsNotNone(event)
        self.assertIn("Blocked command '/status'", event["text"])
        self.assertIn("chat_id=999999", event["text"])

    def test_status_command_with_open_and_no_open_positions(self):
        # Case A: No open positions
        resp = pt.handle_telegram_command("/status", chat_id="12345678", user_id=None,
                                          cfg=self.cfg, con=self.con)
        self.assertIn("BOT STATUS: ACTIVE", resp)
        self.assertIn("Open Positions: None (0 active)", resp)
        self.assertIn("breakout, trend, regime_switch, short_pullback", resp)

        # Case B: With open position
        self._insert_mock_trade(self.con, symbol="SOL/USDT", side="SHORT", strategy="short_pullback",
                                status="OPEN", entry_price=180.0, stop=185.0, cur_stop=185.0, target=169.0)
        resp2 = pt.handle_telegram_command("/status", chat_id="12345678", user_id=None,
                                           cfg=self.cfg, con=self.con)
        self.assertIn("Open Positions: 1", resp2)
        self.assertIn("SOL/USDT SHORT [short_pullback]", resp2)
        self.assertIn("Entry: 180", resp2)
        self.assertIn("Cur Stop: 185", resp2)

    def test_pnl_command_reporting(self):
        # Case A: No closed trades
        resp_empty = pt.handle_telegram_command("/pnl", chat_id="12345678", user_id=None,
                                                cfg=self.cfg, con=self.con)
        self.assertIn("No closed trades recorded so far", resp_empty)

        # Case B: With closed trades
        self._insert_mock_trade(self.con, symbol="BTC/USDT", strategy="breakout", status="CLOSED",
                                pnl=35.50, outcome="WIN", exit_ts=2000, exit_price=71000.0, exit_reason="TARGET")
        self._insert_mock_trade(self.con, symbol="ETH/USDT", strategy="short_pullback", status="CLOSED",
                                pnl=-12.00, outcome="LOSS", exit_ts=3000, exit_price=2600.0, exit_reason="STOP")

        resp = pt.handle_telegram_command("/pnl", chat_id="12345678", user_id=None,
                                          cfg=self.cfg, con=self.con)
        self.assertIn("PERFORMANCE & PnL REPORT", resp)
        self.assertIn("Total Closed Trades: 2", resp)
        self.assertIn("Win Rate: 50.0%", resp)
        self.assertIn("+23.50 USDT", resp)  # 35.50 - 12.00 = 23.50
        self.assertIn("breakout", resp)
        self.assertIn("short_pullback", resp)

    def test_closeall_two_step_confirmation_and_execution(self):
        # Insert 2 open positions
        self._insert_mock_trade(self.con, symbol="BTC/USDT", side="LONG", strategy="breakout",
                                status="OPEN", entry_price=68000.0, qty=0.1)
        self._insert_mock_trade(self.con, symbol="ETH/USDT", side="SHORT", strategy="short_pullback",
                                status="OPEN", entry_price=2500.0, qty=1.0)

        # Step 1: Issue /closeall (without confirm)
        resp1 = pt.handle_telegram_command("/closeall", chat_id="12345678", user_id=None,
                                           cfg=self.cfg, con=self.con)
        self.assertIn("EMERGENCY CLOSEALL CONFIRMATION REQUESTED", resp1)
        self.assertIn("Reply `/closeall confirm` within 60s", resp1)
        self.assertIn("BTC/USDT LONG [breakout]", resp1)
        self.assertIn("ETH/USDT SHORT [short_pullback]", resp1)

        # Verify trades are STILL open in DB
        open_count = self.con.execute("SELECT COUNT(*) FROM trades WHERE status='OPEN'").fetchone()[0]
        self.assertEqual(open_count, 2)

        # Mock ticker prices for clean simulated close
        mock_ex = SimpleNamespace(
            fetch_ticker=lambda sym: {"last": 69000.0 if sym == "BTC/USDT" else 2400.0}
        )

        # Step 2: Issue /closeall confirm
        resp2 = pt.handle_telegram_command("/closeall confirm", chat_id="12345678", user_id=None,
                                           cfg=self.cfg, con=self.con, ex=mock_ex)
        self.assertIn("Emergency close complete", resp2)
        self.assertIn("Closed 2 position(s)", resp2)

        # Verify both trades are now CLOSED in DB with MANUAL_TELEGRAM reason
        closed_trades = self.con.execute(
            "SELECT symbol, status, exit_reason, pnl FROM trades WHERE status='CLOSED'"
        ).fetchall()
        self.assertEqual(len(closed_trades), 2)
        for t in closed_trades:
            self.assertEqual(t["exit_reason"], "MANUAL_TELEGRAM")
            self.assertIsNotNone(t["pnl"])

        # Verify SQLite event log was recorded
        event = self.con.execute(
            "SELECT kind, text FROM events WHERE kind='telegram_closeall'"
        ).fetchone()
        self.assertIsNotNone(event)
        self.assertIn("Closed 2 position(s) via Telegram /closeall", event["text"])

    def test_closeall_cancel(self):
        self._insert_mock_trade(self.con, symbol="SOL/USDT", side="LONG", status="OPEN", entry_price=150.0)

        # Request closeall
        pt.handle_telegram_command("/closeall", chat_id="12345678", user_id=None, cfg=self.cfg, con=self.con)
        self.assertIn("12345678", pt._PENDING_CONFIRMATIONS)

        # Cancel closeall
        resp = pt.handle_telegram_command("/closeall cancel", chat_id="12345678", user_id=None, cfg=self.cfg, con=self.con)
        self.assertIn("Emergency closeall cancelled", resp)
        self.assertNotIn("12345678", pt._PENDING_CONFIRMATIONS)

        # Trade remains open
        open_count = self.con.execute("SELECT COUNT(*) FROM trades WHERE status='OPEN'").fetchone()[0]
        self.assertEqual(open_count, 1)

    def test_closeall_timeout_fails(self):
        self._insert_mock_trade(self.con, symbol="SOL/USDT", side="LONG", status="OPEN", entry_price=150.0)

        # Request closeall
        pt.handle_telegram_command("/closeall", chat_id="12345678", user_id=None, cfg=self.cfg, con=self.con)

        # Artificially expire the confirmation (>60s)
        pt._PENDING_CONFIRMATIONS["12345678"]["expires_at"] = time.time() - 10.0

        resp = pt.handle_telegram_command("/closeall confirm", chat_id="12345678", user_id=None, cfg=self.cfg, con=self.con)
        self.assertIn("timed out or expired", resp)

        # Trade must still be open
        open_count = self.con.execute("SELECT COUNT(*) FROM trades WHERE status='OPEN'").fetchone()[0]
        self.assertEqual(open_count, 1)

    def test_closeall_when_no_open_positions(self):
        resp = pt.handle_telegram_command("/closeall", chat_id="12345678", user_id=None, cfg=self.cfg, con=self.con)
        self.assertIn("No open positions to close", resp)

    def test_help_command(self):
        resp = pt.handle_telegram_command("/help", chat_id="12345678", user_id=None, cfg=self.cfg, con=self.con)
        self.assertIn("/status", resp)
        self.assertIn("/pnl", resp)
        self.assertIn("/closeall", resp)

    def test_process_telegram_updates_loop(self):
        updates = [
            {
                "update_id": 101,
                "message": {
                    "chat": {"id": 12345678},
                    "from": {"id": 12345678},
                    "text": "/status"
                }
            }
        ]
        sent_messages = []

        def mock_send(token, chat_id, text):
            sent_messages.append((chat_id, text))
            return True

        with patch.object(pt, "get_telegram_updates", return_value=updates), \
             patch.object(pt, "send_telegram_message", side_effect=mock_send):
            next_offset = pt.process_telegram_updates(self.cfg, self.con, offset=None)

        self.assertEqual(next_offset, 102)
        self.assertEqual(len(sent_messages), 1)
        self.assertEqual(sent_messages[0][0], 12345678)
        self.assertIn("BOT STATUS: ACTIVE", sent_messages[0][1])

        # Verify offset persisted to SQLite meta
        row = self.con.execute("SELECT v FROM meta WHERE k='tg_offset'").fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(row[0], "102")

    def test_telegram_offset_persisted_in_meta_across_calls(self):
        # Pre-seed meta with last offset 200
        self.con.execute("INSERT OR REPLACE INTO meta (k, v) VALUES ('tg_offset', '200')")
        self.con.commit()

        captured_offsets = []
        def mock_get_updates(token, offset=None, timeout=0):
            captured_offsets.append(offset)
            return [{
                "update_id": 200,
                "message": {"chat": {"id": 12345678}, "from": {"id": 12345678}, "text": "/help"}
            }]

        with patch.object(pt, "get_telegram_updates", side_effect=mock_get_updates), \
             patch.object(pt, "send_telegram_message", return_value=True):
            next_off = pt.process_telegram_updates(self.cfg, self.con, offset=None)

        # Verified: picked up 200 from meta table without needing caller to pass it
        self.assertEqual(captured_offsets, [200])
        self.assertEqual(next_off, 201)

        # Meta table updated to 201
        meta_val = self.con.execute("SELECT v FROM meta WHERE k='tg_offset'").fetchone()[0]
        self.assertEqual(meta_val, "201")


if __name__ == "__main__":
    unittest.main()
