from __future__ import annotations

import json
from pathlib import Path

import pytest

from bidloom.config import Settings
from bidloom.db import Database
from bidloom.models import RawPost
from bidloom.utils import utcnow


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    sources = {
        "telegram": {"enabled": True, "public_channels": ["demo_channel"], "public_preview": True, "limit_per_channel": 10},
        "github": {"enabled": True, "queries": [{"q": "test query", "label": "test"}], "limit_per_query": 5},
        "reddit": {"enabled": True, "use_pullpush_fallback": True, "max_age_days": 120, "pullpush_queries": [{"subreddit": "forhire", "size": 10}], "oauth_searches": []},
        "fl_ru": {"enabled": True, "feed_url": "https://example.invalid/fl.xml", "limit": 10},
        "freelancehunt": {"enabled": True, "feed_url": "https://example.invalid/fh.xml", "limit": 10, "allow_external_ai": False},
        "freelancer": {"enabled": True, "feed_url": "https://example.invalid/freelancer.xml", "limit": 10, "allow_external_ai": False},
        "hackernews": {"enabled": True, "queries": ["looking for a developer"], "limit_per_query": 5, "max_age_days": 30},
        "rss": {"enabled": True, "feeds": [], "limit_per_feed": 5},
        "web_search": {"enabled": False, "queries": [], "limit_per_query": 5},
    }
    config_path = tmp_path / "sources.json"
    config_path.write_text(json.dumps(sources), encoding="utf-8")
    data_dir = tmp_path / "data"
    return Settings(
        _env_file=None,
        data_dir=data_dir,
        db_path=data_dir / "test.db",
        sources_config_path=config_path,
        llm_enabled=False,
        user_display_name="",
        user_telegram="",
        user_email="",
        user_portfolio_url="",
        telegram_api_id=0,
        telegram_api_hash="",
        telegram_phone="",
        telegram_session=str(data_dir / "test_session"),
        telegram_notify_bot_token="",
        telegram_notify_chat_id="",
        github_token="",
        reddit_client_id="",
        reddit_client_secret="",
        min_score_to_show=20.0,
        min_score_for_reply=45.0,
        min_score_to_notify=70.0,
        http_timeout=5.0,
        http_retries=1,
        scheduler_min_interval_minutes=5,
        scheduler_interval_minutes=30,
    )


@pytest.fixture
def repo(settings: Settings) -> Database:
    settings.ensure_dirs()
    return Database(settings.resolved_db_path)


@pytest.fixture
def make_post():
    counter = {"n": 0}

    def _make(
        text: str = "",
        *,
        title: str | None = None,
        body: str | None = None,
        source: str = "test",
        source_label: str = "Test",
        external_id: str | None = None,
        url: str | None = None,
        published_at=None,
        author_name: str | None = None,
        author_username: str | None = None,
        author_url: str | None = None,
        community: str | None = None,
        is_order_listing: bool = False,
        allow_external_ai: bool = True,
        raw: dict | None = None,
    ) -> RawPost:
        counter["n"] += 1
        n = counter["n"]
        if title is None:
            first = (text or "Публикация").splitlines()[0]
            title = first[:100]
        if body is None:
            body = text
        return RawPost(
            source=source,
            source_label=source_label,
            external_id=external_id or f"ext-{n}",
            url=url or f"https://example.test/{source}/{n}",
            title=title,
            body=body,
            published_at=published_at or utcnow(),
            author_name=author_name,
            author_username=author_username,
            author_url=author_url,
            community=community,
            is_order_listing=is_order_listing,
            allow_external_ai=allow_external_ai,
            raw=dict(raw or {}),
        )

    return _make
