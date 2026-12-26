"""Adapter registry: builds all source adapters from settings + sources.json.

Hard v5: freelance exchanges/marketplaces (FL.ru, Freelancehunt, Freelancer.com)
and experimental web search are NOT registered in the runtime pipeline at all.
They remain only as excluded reference rows in bidloom/source_policy.py.
"""

from __future__ import annotations

from typing import Type

from ..config import Settings
from .base import SourceAdapter
from .github_source import GitHubAdapter
from .hackernews import HackerNewsAdapter
from .reddit_source import RedditAdapter
from .rss import GenericRSSAdapter
from .telegram_source import TelegramAdapter

ADAPTER_CLASSES: list[Type[SourceAdapter]] = [
    TelegramAdapter,
    GitHubAdapter,
    RedditAdapter,
    HackerNewsAdapter,
    GenericRSSAdapter,
]

ADAPTER_ORDER = [cls.key for cls in ADAPTER_CLASSES]


def build_all_adapters(settings: Settings, cfg: dict | None = None, repo=None) -> dict[str, SourceAdapter]:
    source_cfg = cfg if cfg is not None else settings.load_sources()
    adapters: dict[str, SourceAdapter] = {}
    for cls in ADAPTER_CLASSES:
        adapter = cls(settings, source_cfg.get(cls.key) or {})
        if repo is not None:
            # Telegram adapter reads sources/keywords/ledger from SQLite when a repo is provided.
            try:
                adapter.repo = repo  # type: ignore[attr-defined]
            except Exception:
                pass
        adapters[cls.key] = adapter
    return adapters


def build_enabled_adapters(
    settings: Settings,
    *,
    only: list[str] | None = None,
    repo=None,
    main_only: bool = True,
) -> list[SourceAdapter]:
    """Enabled adapters for the main search pipeline (always main sources only)."""
    adapters = build_all_adapters(settings, repo=repo)
    selected: list[SourceAdapter] = []
    for key in ADAPTER_ORDER:
        adapter = adapters[key]
        if only is not None and key not in only:
            continue
        if adapter.is_enabled():
            selected.append(adapter)
    return selected
