# Project Collaboration Rules — Crypto Paper Trader & AI Desk

These workspace rules apply automatically to all team members and Antigravity sessions (Remote Agents, Connect over SSH, and local App/IDE).

## Core Safety & Scope
- **Paper trading only**: Never add real-money exchange execution or bypass risk limits (`BOSS_MAX_WEEKLY_LOSS_PCT`, stop requirements, or Telegram two-step confirmation).
- **Preserve safe defaults**: Keep `AI_DESK_ENABLED=false`, `AI_DESK_MODE=shadow`, and `AI_FAIL_OPEN=true` as defaults in code and `.env.example`.
- **Keep `paper_trader.py` backwards compatible**: Preserve all CLI commands (`run`, `loop`, `report`, `backtest`, `telegram`, `boss_review`) and database schema migrations.
- **No unapproved production changes**: Never deploy to AWS EC2, restart systemd services, or modify production environments unless explicitly instructed by the user.

## Secrets & Repository Hygiene
- **Never commit secrets or runtime state**: `.env`, `.env.production`, API keys (`GEMINI_API_KEY`, `TELEGRAM_TOKEN`), SQLite files (`*.db`), `cache_data/`, `cloudflared.exe`, and generated dashboards (`docs/index.html`, `docs/desk.html`, `docs/desk_feed.json`) must remain untracked/ignored.
- Update `.env.example` whenever adding or renaming environment variables.

## Git Workflow & Required Verification
- Work on short-lived feature branches (`feature/<topic>`) and open Pull Requests against `main` instead of pushing untested edits directly to `main`.
- Before committing or opening a PR, always run and pass:
  - `python -m compileall -q paper_trader.py dry_run_phase3.py src tests scripts`
  - `python -m unittest discover -s tests -v`
  - `python scripts/dry_run_ai_desk.py` (when touching `src/ai_desk/` or `src/dashboard/`)
