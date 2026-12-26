"""FL.ru adapter — reads the official public project RSS feed.

Only the RSS feed is requested. Project HTML pages are not crawled (FL.ru
robots.txt disallows them). Each item is a public order listing; budgets are
often present in the title, e.g. "(Бюджет: 600 ₽)".
"""

from __future__ import annotations

import re

from ..models import FetchResult
from .base import SourceAdapter, SourceHTTPError
from .rss_common import entry_to_post, fetch_feed_bytes, parse_feed

_FL_ID_RE = re.compile(r"/projects/(\d+)", re.IGNORECASE)
_FOR_ALL_IN_PARENS_RE = re.compile(r",?\s*для\s+всех\)\s*$", re.IGNORECASE)
_FOR_ALL_STANDALONE_RE = re.compile(r"\s*\(для\s+всех\)\s*$", re.IGNORECASE)


def _fl_external_id(link: str, entry) -> str:
    match = _FL_ID_RE.search(link)
    if match:
        return match.group(1)
    return str(entry.get("id") or link)


def _fl_title(title: str, body: str, categories: list[str]) -> str:
    cleaned = _FOR_ALL_STANDALONE_RE.sub("", title)
    cleaned = _FOR_ALL_IN_PARENS_RE.sub(")", cleaned)
    return cleaned.strip()


class FLRuAdapter(SourceAdapter):
    key = "fl_ru"
    label = "FL.ru"
    kind = "rss"

    def fetch(self, *, limit: int | None = None) -> FetchResult:
        feed_url = self.cfg.get("feed_url") or "https://www.fl.ru/rss/all.xml"
        max_items = int(limit or self.cfg.get("limit") or 50)
        allow_ai = bool(self.cfg.get("allow_external_ai", True))
        content = fetch_feed_bytes(feed_url, timeout=self.settings.http_timeout, retries=self.settings.http_retries)
        parsed = parse_feed(content)
        if not parsed.entries:
            raise SourceHTTPError("Лента FL.ru не содержит публикаций.")
        posts = []
        seen: set[str] = set()
        for entry in parsed.entries[:max_items]:
            post = entry_to_post(
                entry,
                source=self.key,
                source_label=self.label,
                is_order_listing=True,
                allow_external_ai=allow_ai,
                title_cleanup=_fl_title,
                external_id_fn=_fl_external_id,
            )
            if post and post.external_id not in seen:
                seen.add(post.external_id)
                posts.append(post)
        return FetchResult(
            source=self.key,
            posts=posts,
            status="ok",
            raw_count=len(parsed.entries),
            notes=[f"Официальная RSS-лента заказов FL.ru: получено {len(posts)} из {len(parsed.entries)} записей."],
        )
