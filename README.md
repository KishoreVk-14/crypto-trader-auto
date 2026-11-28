# Crypto Paper Trader & AI Trading Desk

A crypto strategy backtesting, forward-testing, and shadow AI trading desk platform. **Paper trading only**: this repository does not execute real-money exchange orders.

## Local setup

Use Python 3.11 or newer:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
cp .env.example .env             # Optional: configure env vars locally (never commit .env)
python paper_trader.py --help
```

### Core CLI commands

- `python paper_trader.py backtest` — fetch market history and run a historical backtest.
- `python paper_trader.py run` — execute one paper-trading scan and rebuild dashboards.
- `python paper_trader.py loop` — continuously scan after candle closes and serve Telegram controls.
- `python paper_trader.py report` — rebuild `docs/index.html`, `docs/desk.html`, and `docs/desk_feed.json` from the local journal.
- `python paper_trader.py telegram` — run the interactive Telegram listener (`/status`, `/pnl`, `/closeall`).
- `python paper_trader.py boss_review` — run The Boss weekly circuit breaker audit and report card.

### Phase 4A AI Desk dry run & test suite

Run the deterministic unit test suite (95 tests across core engine, filters, Telegram controls, and AI Desk):

```bash
python -m unittest discover -s tests -v
```

Run the local AI Desk War Room simulator (builds sample `docs/desk.html` and `docs/desk_feed.json`):

```bash
python scripts/dry_run_ai_desk.py
```

## Production strategy profile (Phase 3)

Recommended environment profile (documented in `.env.example`):

- `STRATEGIES_ENABLED=breakout,regime_switch,short_pullback`
- `BTC_REGIME_FILTER=true` with `BTC_FILTER_STRATEGIES=short_pullback,regime_switch,pullback`
- `PULLBACK_4H_CONFIRM=true` (`PULLBACK_4H_MODE=regime`)
- `EXIT_BE_R=1.2`, `EXIT_TRAIL_R=0.0`
- `AI_DESK_ENABLED=false`, `AI_DESK_MODE=shadow`, `AI_FAIL_OPEN=true`

Unknown strategy names are rejected at startup. Open paper positions continue to be monitored and exited even if their strategy is later disabled.

## Collaborating with Antigravity Remote

Multiple developers can work on this repository concurrently using Git branches and Pull Requests:

### Option A: Antigravity Remote Agents (Cloud Sandbox via GitHub)
*(Requires a personal Google Account with Google AI Pro or Google AI Ultra)*
1. Open [antigravity.google.com](https://antigravity.google.com), the Antigravity App (**Projects > + > New Remote Project**), or `agy --remote-agent`.
2. Authorize **GitHub** via OAuth and attach `KishoreVk-14/crypto-trader-auto`.
3. Create a feature branch per task (e.g., `git checkout -b feature/<your-name>-<topic>`), run `python -m unittest discover -s tests -v`, and open a Pull Request into `main`.

### Option B: Antigravity Connect over SSH (Shared Linux / EC2 Dev Server)
*(Works with personal Google, Google Workspace, Pay-As-You-Go, and Gemini Enterprise accounts)*
1. Create a **separate Linux user account** (`$HOME`) for each developer on the 64-bit Linux server (do not share one `$HOME` across teammates).
2. Each developer clones the repo into their own home folder (`~/crypto-trader-auto`), creates their own `.venv` and `.env`, and connects in the Antigravity App via **Projects > + > SSH Host…**.

> **Note:** Antigravity **Remote Control** is single-user only (it requires signing in with the exact same Google Account on host and client) and should not be shared across teammates.

## GitHub Actions

The **Paper trader validation** workflow runs on pushes to `main`, pull requests, and manual dispatch. Automatic runs install `requirements.txt`, byte-compile all Python modules, run `python -m unittest discover -s tests -v`, and verify CLI startup.

To run a historical backtest, open **Actions → Paper trader validation → Run workflow** and enable **Run the network-dependent historical backtest**.

## Safety and limitations

- CI does not deploy to AWS, place real orders, or automatically edit/merge strategy code.
- Never commit exchange keys, Gemini API keys, Telegram tokens, `.env` files, `*.db` SQLite journals, or generated HTML files under `docs/`.
- Backtest output is diagnostic, not evidence of future profitability. Always keep `AI_DESK_MODE=shadow` until counterfactual shadow results validate any promotion to live sizing.
