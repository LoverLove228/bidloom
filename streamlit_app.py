"""Hosted sandbox entrypoint for Bidloom.

Run locally with real data:      streamlit run app.py
Run the public sandbox demo:     streamlit run streamlit_app.py

The sandbox uses an isolated data directory in the system temp folder and
seeds it with fictional sample leads from demo/bidloom-demo.db. It never
touches local project data, .env files or saved Telegram sessions. Set
BIDLOOM_DEMO_MODE=0 to disable this behaviour.
"""
from __future__ import annotations

import os
import runpy
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _prepare_sandbox() -> None:
    demo = os.environ.get("BIDLOOM_DEMO_MODE", "1").strip().lower() not in {"0", "false", "no"}
    if not demo:
        return
    sandbox = Path(tempfile.gettempdir()) / "bidloom-sandbox"
    (sandbox / "data").mkdir(parents=True, exist_ok=True)
    (sandbox / "config").mkdir(parents=True, exist_ok=True)
    os.environ["BIDLOOM_DATA_ROOT"] = str(sandbox)
    os.environ["BIDLOOM_ENV_PATH"] = str(sandbox / ".env")
    # Never inherit real credentials or API keys in the public sandbox.
    for key in (
        "LLM_API_KEY", "LLM_ENABLED", "GITHUB_TOKEN", "TELEGRAM_API_ID", "TELEGRAM_API_HASH",
        "TELEGRAM_PHONE", "TELEGRAM_NOTIFY_BOT_TOKEN", "TELEGRAM_NOTIFY_CHAT_ID",
        "REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET",
    ):
        os.environ.pop(key, None)
    sources_src = ROOT / "config" / "sources.json"
    sources_dst = sandbox / "config" / "sources.json"
    if sources_src.exists() and not sources_dst.exists():
        shutil.copy2(sources_src, sources_dst)
    db = sandbox / "data" / "bidloom.db"
    seed = ROOT / "demo" / "bidloom-demo.db"
    if not db.exists() and seed.exists():
        shutil.copy2(seed, db)


_prepare_sandbox()
runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
