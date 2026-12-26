# Bidloom

**Local-first workspace for finding paid projects in public conversations.**

Bidloom collects commercial requests from Telegram, GitHub, Hacker News, Reddit and RSS, separates real paid orders from vacancies and noise, explains every lead with a transparent score, extracts public contact routes and prepares reply drafts. It runs on a laptop or in a container, keeps data in SQLite, and never sends messages to anyone automatically.

[Live demo](#live-demo) · [Architecture](#architecture) · [Configuration](#configuration) · [Local setup](#installation)

![Bidloom dashboard](docs/screenshots/dashboard.png)

## What it does

- **Multi-source collection.** Telegram public channel previews (and optional authorized access through Telethon), GitHub issues, Hacker News, Reddit OAuth or PullPush fallback, and arbitrary RSS feeds. One adapter registry powers both the UI and diagnostics.
- **Strict relevance filtering.** The visibility rules keep commercial orders with a direct contact route, RU/EN language, and a budget in RUB/USD or no stated budget. Vacancies, ads, non-commercial posts, limited platforms and other currencies are stored with an exclusion reason instead of being silently deleted.
- **Explainable scoring.** A 0–100 score combines intent, specificity, budget, freshness, contactability, competition, feasibility and deal probability. Each lead shows the breakdown, evidence facts, assumptions and red flags.
- **Contact extraction.** Finds public Telegram usernames, e-mail addresses, profile links and reply routes. Each route is classified as direct, requiring registration, or limited, so the user knows how the reply can be sent.
- **Reply drafts.** Generates four styles (short, detailed, business, friendly) from a local template. An optional Qwen or other compatible chat-completions endpoint can polish replies; without a provider or network the template path still works. Drafts are edited and copied manually.
- **Feedback loop.** User ratings adjust future scores with bounded, feature-level corrections.
- **Sources workspace.** Add Telegram channels and groups by link, import lists, discover candidates from dialogs or public sources, maintain keyword dictionaries, check source health and record run history.
- **Automation.** Background search jobs, an optional scheduler, a Telegram monitor and optional Telegram bot notifications. Search runs do not block the interface.
- **Local data management.** SQLite storage, schema migrations, backups, integrity checks, logs, an error journal and CSV export.

![Best direct leads](docs/screenshots/best-leads.png)

![Reply drafts](docs/screenshots/replies.png)

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.12+ |
| Interface | Streamlit with custom CSS, pandas, Altair |
| Domain logic | Pydantic 2, heuristic analyzer, scoring engine, reply generator, feedback learner |
| Collection | HTTPX, feedparser, BeautifulSoup, Telethon 1.x |
| Storage | SQLite with versioned schema migrations |
| Jobs | Background threads, APScheduler, daemon Telegram monitor |
| Optional AI | Qwen or any compatible chat-completions endpoint |
| Delivery | Docker, `render.yaml`, Streamlit sandbox entrypoint |

## Architecture

```text
Telegram · GitHub · Hacker News · Reddit · RSS
                    │
                    ▼
        source adapters + SourceConfigStore
                    │
                    ▼
  normalise → deduplicate → keyword / heuristic filter
                    │
                    ▼
 contact extraction → analysis → scoring → reply generation
                    │
                    ▼
          SQLite (posts, leads, replies,
        feedback, runs, events, Telegram ledger)
                    │
                    ▼
  Streamlit workspace · scheduler · monitor · notifier
```

- `CollectionPipeline` orchestrates one search run, writes `source_runs`, posts and leads, and emits events shown in diagnostics.
- `HybridAnalyzer` always runs deterministic heuristics first; an LLM is only asked for candidates when it is enabled and configured. Failures fall back to heuristics.
- `Database` is the single persistence layer. Schema upgrades are applied in `_migrate()` and preserve existing data.
- The Streamlit app is the control plane. Search jobs run in background threads managed by `SearchJobManager`; the Telegram monitor is a daemon thread with a cooperative stop.
- The sandbox entrypoint starts the same application against a fictional SQLite snapshot, so every screen and interaction is live.

## Project structure

```text
bidloom/
├── app.py                      # Streamlit workspace (dashboard, leads, sources, settings)
├── streamlit_app.py            # public sandbox entrypoint
├── bidloom/
│   ├── ai/                     # heuristics, analyzer, scorer, contacts, replies, feedback
│   ├── db/                     # Database, schema.sql, migrations
│   ├── sources/                # Telegram, GitHub, HN, Reddit, RSS adapters + registry
│   ├── telegram/               # Telethon gateway, collector, discovery, monitor, keywords
│   ├── analytics.py            # counts, views, source statistics
│   ├── config.py               # Pydantic settings and storage paths
│   ├── pipeline.py             # collection pipeline
│   ├── scheduler.py            # APScheduler wrapper
│   └── services.py             # reply variants and re-analysis helpers
├── config/sources.json         # default queries and Telegram channels
├── demo/bidloom-demo.db        # fictional sample leads for the sandbox
├── scripts/seed_demo.py        # rebuilds the sample database offline
├── tests/                      # unit, integration, UI smoke tests
├── assets/                     # application icons
├── docs/screenshots/
├── Dockerfile
├── docker-compose.yml
├── render.yaml
├── requirements.txt
└── pyproject.toml
```

## Installation

Requirements: Python 3.12+ (tested with 3.12–3.15). Node.js is not needed.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
cp .env.example .env
python -m bidloom.cli init-db
```

For the test suite install the dev extra as well:

```bash
python -m pip install -e ".[dev]"
```

### Docker

```bash
cp .env.example .env
docker compose up --build
```

The UI is available at <http://127.0.0.1:8501>.

## Running

| Task | Command |
|---|---|
| Local workspace with your data | `streamlit run app.py` |
| Public sandbox with sample data | `streamlit run streamlit_app.py` |
| CLI database init | `python -m bidloom.cli init-db` |
| Scheduler only | `python -m bidloom.cli run-scheduler` |
| Test suite | `python -m pytest -q` |
| Docker | `docker compose up --build` |

The sandbox entrypoint sets `BIDLOOM_DATA_ROOT` to a temporary `bidloom-sandbox` directory, copies `demo/bidloom-demo.db` there on first run and strips API credentials from the environment. It never reads or writes the local `data/` directory. Set `BIDLOOM_DEMO_MODE=0` to use `streamlit_app.py` as a plain launcher.

## Configuration

All settings are environment variables or fields in `.env`. `.env.example` documents them; secrets are never committed.

| Variable | Purpose | Default |
|---|---|---|
| `APP_NAME` | Display name | `Bidloom` |
| `DATA_DIR`, `DB_PATH` | Data directory and SQLite file | `data/`, `data/bidloom.db` |
| `LLM_ENABLED` | Enable optional LLM refinement | `false` |
| `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` | Compatible chat-completions endpoint | Ollama / `qwen3:8b` when enabled |
| `USER_DISPLAY_NAME`, `USER_TELEGRAM`, `USER_EMAIL`, `USER_PORTFOLIO_URL` | Optional signature fields for replies | empty |
| `TELEGRAM_API_ID`, `TELEGRAM_API_HASH`, `TELEGRAM_PHONE` | Telethon user session for private/restricted sources | empty |
| `TELEGRAM_NOTIFY_BOT_TOKEN`, `TELEGRAM_NOTIFY_CHAT_ID` | Optional bot notifications | empty |
| `GITHUB_TOKEN` | Optional read-only token to raise GitHub API limits | empty |
| `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`, `REDDIT_USER_AGENT` | Reddit OAuth; PullPush is used as fallback | empty |
| `HTTP_TIMEOUT`, `HTTP_RETRIES`, `RESPECT_ROBOTS_TXT` | Collection HTTP policy | `25`, `3`, `true` |
| `SCHEDULER_INTERVAL_MINUTES`, `SCHEDULER_RUN_ON_START` | Scheduler cadence | `30`, `false` |
| `BIDLOOM_DATA_ROOT`, `BIDLOOM_ENV_PATH` | Override storage root and `.env` location | project directory |
| `BIDLOOM_DEMO_MODE` | Sandbox seed mode for `streamlit_app.py` | `1` |

The Telegram session file and `.env` are stored outside Git. Real collection limits depend on the credentials, network access and the rules of each source; the UI shows `unavailable` or `no_access` when a source cannot be reached instead of substituting demo data.

## Live demo

**Sandbox:** [bidloom.onrender.com](https://bidloom.onrender.com)

The public sandbox runs the real Streamlit application on Render's free web service against ten fictional publications in `demo/bidloom-demo.db`. No Telegram account, API key or external API is configured there, so searches against live sources are expected to report missing credentials. The container filesystem is ephemeral and resets when Render restarts the service. Demo content is synthetic and safe to explore.

The same repository can be imported into Streamlit Community Cloud with `streamlit_app.py` as the main file; it uses the same sandbox defaults.

## Deployment

`render.yaml` defines a free Docker web service with `/_stcore/health` as the health check and `BIDLOOM_DEMO_MODE=true`. The Docker image honours the host's `PORT` variable and runs Streamlit on `0.0.0.0`.

A free Render instance sleeps after inactivity and does not keep local files between restarts. For real use, run Bidloom locally, mount a persistent data directory, or attach a persistent disk on a host that offers one. No paid resources are required for the public sandbox.

## Tests

```bash
python -m pytest -q
```

The suite covers heuristics and scoring, deduplication and contact policies, reply generation, Telegram source handling, database migrations, settings, the pipeline, notifier, scheduler, strict visibility rules and a UI smoke test. The repository's current suite contains 143 tests.
