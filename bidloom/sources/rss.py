"""Generic configurable RSS/Atom adapter.

Feeds are declared in config/sources.json -> "rss": {"feeds": [...]}.
An entry may be a URL string or an object:
  {"url": "...", "label": "Forum", "order_listing": false, "allow_external_ai": true}
"""

from __future__ import annotations

from typing import Any

from ..models import FetchResult, RawPost
from .base import RobotsChecker, SourceAdapter, SourceHTTPError
from .rss_common import entry_to_post, fetch_feed_bytes, parse_feed


class GenericRSSAdapter(SourceAdapter):
    key = "rss"
    label = "RSS-ленты"
    kind = "rss"

    def _feeds(self) -> list[dict[str, Any]]:
        feeds = self.cfg.get("feeds") or []
        out: list[dict[str, Any]] = []
        for item in feeds:
            if isinstance(item, str):
                out.append({"url": item, "label": "RSS", "order_listing": False, "allow_external_ai": True})
            elif isinstance(item, dict) and item.get("url"):
                out.append(
                    {
                        "url": str(item["url"]),
                        "label": str(item.get("label") or "RSS"),
                        "order_listing": bool(item.get("order_listing", False)),
                        "allow_external_ai": bool(item.get("allow_external_ai", True)),
                    }
                )
        return out

    def fetch(self, *, limit: int | None = None) -> FetchResult:
        feeds = self._feeds()
        if not feeds:
            return FetchResult(source=self.key, status="skipped", error="Пользовательские RSS-ленты не настроены (config/sources.json → rss.feeds).")
        max_items = int(limit or self.cfg.get("limit_per_feed") or 20)
        robots = RobotsChecker(enabled=self.settings.respect_robots_txt, timeout=10.0)
        posts: list[RawPost] = []
        notes: list[str] = []
        errors: list[str] = []
        ok_feeds = 0
        for feed in feeds:
            url = feed["url"]
            if not robots.allowed(url):
                errors.append(f"{feed['label']}: robots.txt запрещает загрузку {url}")
                continue
            try:
                content = fetch_feed_bytes(url, timeout=self.settings.http_timeout, retries=self.settings.http_retries)
                parsed = parse_feed(content)
                count = 0
                for entry in parsed.entries[:max_items]:
                    post = entry_to_post(
                        entry,
                        source=self.key,
                        source_label=feed["label"],
                        is_order_listing=feed["order_listing"],
                        allow_external_ai=feed["allow_external_ai"],
                    )
                    if post:
                        posts.append(post)
                        count += 1
                ok_feeds += 1
                notes.append(f"{feed['label']}: {count} записей")
            except SourceHTTPError as exc:
                errors.append(f"{feed['label']}: {exc}")
        if ok_feeds == 0:
            raise SourceHTTPError("; ".join(errors) or "Ни одну RSS-ленту не удалось загрузить.")
        status = "ok" if not errors else "partial"
        return FetchResult(
            source=self.key,
            posts=posts,
            status=status,
            error="; ".join(errors) if errors else None,
            raw_count=len(posts),
            notes=notes + errors,
        )
