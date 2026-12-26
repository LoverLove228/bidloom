"""Safe, validated editing of config/sources.json from the UI.

Built-in adapters are toggled on/off; custom Telegram channels, RSS feeds,
Reddit subreddits and search queries can be added or removed. Writes are atomic.
"""

from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .config import Settings
from .sources.registry import ADAPTER_ORDER

_USERNAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{4,31}$")
_SUBREDDIT_RE = re.compile(r"^[A-Za-z0-9_]{2,21}$")

MAX_TELEGRAM_CHANNELS = 100
MAX_RSS_FEEDS = 50
MAX_REDDIT_SUBS = 30
MAX_GITHUB_QUERIES = 20
MAX_HN_QUERIES = 20


class SourceConfigError(ValueError):
    pass


class SourceConfigStore:
    def __init__(self, settings: Settings):
        self.path: Path = settings.resolved_sources_config_path
        self._lock = threading.RLock()

    # ------------------------------------------------------------- file IO
    def load(self) -> dict[str, Any]:
        with self._lock:
            if not self.path.exists():
                return {}
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise SourceConfigError(f"Не удалось прочитать {self.path.name}: {exc}") from exc
            if not isinstance(data, dict):
                raise SourceConfigError("config/sources.json должен содержать JSON-объект.")
            return data

    def _save(self, data: dict[str, Any]) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, self.path)

    def _section(self, data: dict[str, Any], key: str) -> dict[str, Any]:
        section = data.get(key)
        if not isinstance(section, dict):
            section = {}
            data[key] = section
        return section

    @staticmethod
    def _clean_query(value: str) -> str:
        query = (value or "").strip()
        if not query:
            raise SourceConfigError("Пустой поисковый запрос.")
        if len(query) > 200 or "\n" in query or "\r" in query:
            raise SourceConfigError("Запрос слишком длинный или содержит перевод строки (максимум 200 символов).")
        return query

    # ------------------------------------------------------------- adapters
    def set_enabled(self, key: str, enabled: bool) -> bool:
        if key not in ADAPTER_ORDER:
            raise SourceConfigError(f"Неизвестный источник: {key}")
        with self._lock:
            data = self.load()
            self._section(data, key)["enabled"] = bool(enabled)
            self._save(data)
            return bool(enabled)

    def adapter_enabled(self, key: str) -> bool:
        return bool(self.load().get(key, {}).get("enabled", True))

    # ------------------------------------------------------------- Telegram
    def telegram_channels(self) -> list[str]:
        raw = self.load().get("telegram", {}).get("public_channels", []) or []
        result: list[str] = []
        for item in raw:
            if isinstance(item, str):
                result.append(item)
            elif isinstance(item, dict) and item.get("username"):
                result.append(str(item["username"]))
        return result

    def add_telegram_channel(self, username: str) -> str:
        name = (username or "").strip()
        if name.startswith("https://t.me/") or name.startswith("t.me/"):
            name = name.split("/")[-1]
        name = name.lstrip("@").strip("/")
        if not _USERNAME_RE.fullmatch(name) or name.lower() in {"joinchat"}:
            raise SourceConfigError("Укажите публичный @username канала или группы (5–32 символа: латиница, цифры, _). Приватные invite-ссылки не поддерживаются.")
        with self._lock:
            data = self.load()
            section = self._section(data, "telegram")
            channels = section.setdefault("public_channels", [])
            existing = {str(c.get("username") if isinstance(c, dict) else c).lower() for c in channels}
            if name.lower() in existing:
                raise SourceConfigError(f"@{name} уже добавлен.")
            if len(channels) >= MAX_TELEGRAM_CHANNELS:
                raise SourceConfigError(f"Достигнут лимит {MAX_TELEGRAM_CHANNELS} Telegram-каналов.")
            channels.append(name)
            section["enabled"] = True
            self._save(data)
            return name

    def remove_telegram_channel(self, username: str) -> None:
        target = (username or "").lstrip("@").lower()
        with self._lock:
            data = self.load()
            section = self._section(data, "telegram")
            channels = section.get("public_channels", []) or []
            kept = [c for c in channels if str(c.get("username") if isinstance(c, dict) else c).lower() != target]
            if len(kept) == len(channels):
                raise SourceConfigError(f"Канал @{username} не найден.")
            section["public_channels"] = kept
            self._save(data)

    # ------------------------------------------------- Telegram discovery cfg
    def telegram_discovery(self) -> dict[str, Any]:
        raw = self.load().get("telegram", {}).get("discovery", {}) or {}
        queries = raw.get("web_queries") if isinstance(raw, dict) else []
        catalogs = raw.get("catalog_urls") if isinstance(raw, dict) else []
        return {
            "web_queries": [str(q) for q in (queries or []) if str(q).strip()][:12],
            "catalog_urls": [str(u).strip() for u in (catalogs or []) if str(u).strip()][:10],
        }

    def set_telegram_discovery(self, *, web_queries: list[str] | None = None, catalog_urls: list[str] | None = None) -> dict[str, Any]:
        clean_queries: list[str] = []
        for query in (web_queries or [])[:12]:
            q = (query or "").strip()
            if not q:
                continue
            if len(q) > 200 or "\n" in q or "\r" in q:
                raise SourceConfigError("Поисковый запрос слишком длинный или содержит перевод строки (максимум 200 символов).")
            clean_queries.append(q)
        clean_catalogs: list[str] = []
        for url in (catalog_urls or [])[:10]:
            u = (url or "").strip()
            if not u:
                continue
            try:
                parts = urlsplit(u)
            except ValueError as exc:
                raise SourceConfigError(f"Некорректный URL каталога: {u[:60]}") from exc
            if parts.scheme not in {"http", "https"} or not parts.netloc:
                raise SourceConfigError(f"URL каталога должен начинаться с http:// или https://: {u[:60]}")
            if parts.username or parts.password:
                raise SourceConfigError("URL каталога не должен содержать логин/пароль.")
            if len(u) > 600:
                raise SourceConfigError("Слишком длинный URL каталога.")
            clean_catalogs.append(u)
        with self._lock:
            data = self.load()
            section = self._section(data, "telegram")
            section["discovery"] = {"web_queries": clean_queries, "catalog_urls": clean_catalogs}
            self._save(data)
        return {"web_queries": clean_queries, "catalog_urls": clean_catalogs}

    # ------------------------------------------------------------------ RSS
    def rss_feeds(self) -> list[dict[str, Any]]:
        feeds = self.load().get("rss", {}).get("feeds", []) or []
        out: list[dict[str, Any]] = []
        for item in feeds:
            if isinstance(item, str):
                out.append({"url": item, "label": "RSS", "order_listing": False, "allow_external_ai": True})
            elif isinstance(item, dict) and item.get("url"):
                out.append({
                    "url": str(item["url"]), "label": str(item.get("label") or "RSS"),
                    "order_listing": bool(item.get("order_listing", False)),
                    "allow_external_ai": bool(item.get("allow_external_ai", True)),
                })
        return out

    def add_rss_feed(self, url: str, label: str = "", *, order_listing: bool = False, allow_external_ai: bool = True) -> dict[str, Any]:
        url = (url or "").strip()
        try:
            parts = urlsplit(url)
        except ValueError as exc:
            raise SourceConfigError("Некорректный URL ленты.") from exc
        if parts.scheme not in {"http", "https"} or not parts.netloc:
            raise SourceConfigError("URL ленты должен начинаться с http:// или https://")
        if parts.username or parts.password:
            raise SourceConfigError("URL не должен содержать логин/пароль.")
        if len(url) > 600:
            raise SourceConfigError("Слишком длинный URL.")
        entry = {
            "url": url,
            "label": ((label or "").strip() or parts.netloc)[:80],
            "order_listing": bool(order_listing),
            "allow_external_ai": bool(allow_external_ai),
        }
        with self._lock:
            data = self.load()
            section = self._section(data, "rss")
            feeds = section.setdefault("feeds", [])
            if any((f.get("url") if isinstance(f, dict) else f) == url for f in feeds):
                raise SourceConfigError("Такая RSS-лента уже добавлена.")
            if len(feeds) >= MAX_RSS_FEEDS:
                raise SourceConfigError(f"Достигнут лимит {MAX_RSS_FEEDS} RSS-лент.")
            feeds.append(entry)
            section["enabled"] = True
            self._save(data)
            return entry

    def remove_rss_feed(self, url: str) -> None:
        target = (url or "").strip()
        with self._lock:
            data = self.load()
            section = self._section(data, "rss")
            feeds = section.get("feeds", []) or []
            kept = [f for f in feeds if (f.get("url") if isinstance(f, dict) else f) != target]
            if len(kept) == len(feeds):
                raise SourceConfigError("RSS-лента не найдена.")
            section["feeds"] = kept
            self._save(data)

    # --------------------------------------------------------------- Reddit
    def reddit_subreddits(self) -> list[str]:
        cfg = self.load().get("reddit", {})
        names: list[str] = []
        for item in (cfg.get("pullpush_queries") or []) + (cfg.get("oauth_searches") or []):
            if isinstance(item, dict) and item.get("subreddit"):
                name = str(item["subreddit"]).strip()
                if name and name not in names:
                    names.append(name)
        return names

    def add_reddit_subreddit(self, name: str) -> str:
        sub = (name or "").strip()
        if sub.lower().startswith("r/"):
            sub = sub[2:]
        sub = sub.strip("/")
        if not _SUBREDDIT_RE.fullmatch(sub):
            raise SourceConfigError("Название сабреддита: 2–21 символ (латиница, цифры, _).")
        with self._lock:
            data = self.load()
            section = self._section(data, "reddit")
            pp = section.setdefault("pullpush_queries", [])
            oauth = section.setdefault("oauth_searches", [])
            existing = {str(q.get("subreddit", "")).lower() for q in pp + oauth if isinstance(q, dict)}
            if sub.lower() in existing:
                raise SourceConfigError(f"r/{sub} уже добавлен.")
            if len(self.reddit_subreddits()) >= MAX_REDDIT_SUBS:
                raise SourceConfigError(f"Достигнут лимит {MAX_REDDIT_SUBS} сабреддитов.")
            pp.append({"subreddit": sub, "size": 50})
            oauth.append({"subreddit": sub, "query": None, "limit": 50})
            section["enabled"] = True
            category = section.setdefault("seller_title_tags", ["[for hire]", "[forhire]", "(for hire)", "[fh]", "[offer]"])
            if not isinstance(category, list):
                section["seller_title_tags"] = ["[for hire]", "[forhire]", "(for hire)", "[fh]", "[offer]"]
            self._save(data)
            return sub

    def remove_reddit_subreddit(self, name: str) -> None:
        target = (name or "").strip().lower().removeprefix("r/")
        with self._lock:
            data = self.load()
            section = self._section(data, "reddit")
            changed = False
            for key in ("pullpush_queries", "oauth_searches"):
                items = section.get(key, []) or []
                kept = [q for q in items if not (isinstance(q, dict) and str(q.get("subreddit", "")).lower() == target)]
                if len(kept) != len(items):
                    changed = True
                    section[key] = kept
            if not changed:
                raise SourceConfigError(f"r/{name} не найден.")
            self._save(data)

    # --------------------------------------------------------------- GitHub
    def github_queries(self) -> list[dict[str, str]]:
        raw = self.load().get("github", {}).get("queries", []) or []
        out: list[dict[str, str]] = []
        for item in raw:
            if isinstance(item, str):
                out.append({"q": item, "label": ""})
            elif isinstance(item, dict) and item.get("q"):
                out.append({"q": str(item["q"]), "label": str(item.get("label") or "")})
        return out

    def add_github_query(self, query: str, label: str = "") -> dict[str, str]:
        q = self._clean_query(query)
        entry = {"q": q, "label": (label or "").strip()[:40]}
        with self._lock:
            data = self.load()
            section = self._section(data, "github")
            queries = section.setdefault("queries", [])
            if any((x.get("q") if isinstance(x, dict) else x) == q for x in queries):
                raise SourceConfigError("Такой GitHub-запрос уже есть.")
            if len(queries) >= MAX_GITHUB_QUERIES:
                raise SourceConfigError(f"Достигнут лимит {MAX_GITHUB_QUERIES} запросов.")
            queries.append(entry)
            section["enabled"] = True
            self._save(data)
            return entry

    def remove_github_query(self, query: str) -> None:
        target = (query or "").strip()
        with self._lock:
            data = self.load()
            section = self._section(data, "github")
            queries = section.get("queries", []) or []
            kept = [x for x in queries if (x.get("q") if isinstance(x, dict) else x) != target]
            if len(kept) == len(queries):
                raise SourceConfigError("GitHub-запрос не найден.")
            section["queries"] = kept
            self._save(data)

    # ----------------------------------------------------------- Hacker News
    def hn_queries(self) -> list[str]:
        return [str(q) for q in (self.load().get("hackernews", {}).get("queries", []) or [])]

    def add_hn_query(self, query: str) -> str:
        q = self._clean_query(query)
        with self._lock:
            data = self.load()
            section = self._section(data, "hackernews")
            queries = [str(x) for x in (section.get("queries") or [])]
            if q in queries:
                raise SourceConfigError("Такой HN-запрос уже есть.")
            if len(queries) >= MAX_HN_QUERIES:
                raise SourceConfigError(f"Достигнут лимит {MAX_HN_QUERIES} запросов.")
            queries.append(q)
            section["queries"] = queries
            section["enabled"] = True
            self._save(data)
            return q

    def remove_hn_query(self, query: str) -> None:
        target = (query or "").strip()
        with self._lock:
            data = self.load()
            section = self._section(data, "hackernews")
            queries = [str(x) for x in (section.get("queries") or [])]
            if target not in queries:
                raise SourceConfigError("HN-запрос не найден.")
            section["queries"] = [q for q in queries if q != target]
            self._save(data)
