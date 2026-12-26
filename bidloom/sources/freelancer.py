"""Freelancer.com adapter — reads the official public "New Projects" RSS feed.

Only the public feed https://www.freelancer.com/rss.xml is requested; project
HTML pages are not crawled. Every item is a public project listing, so
is_order_listing=True. External LLM processing is disabled by default
(allow_external_ai=false) — local heuristics still classify the project.
"""

from __future__ import annotations

import re

from ..models import FetchResult
from .base import SourceAdapter, SourceHTTPError
from .rss_common import entry_to_post, fetch_feed_bytes, parse_feed

_FREELANCER_ID_RE = re.compile(r"/projects/[^/]+/[^/]*?(\d+)\.html", re.IGNORECASE)
_GUID_ID_RE = re.compile(r"(\d+)$")


def _freelancer_external_id(link: str, entry) -> str:
    match = _FREELANCER_ID_RE.search(link)
    if match:
        return match.group(1)
    guid = str(entry.get("id") or entry.get("guid") or "")
    match = _GUID_ID_RE.search(guid)
    if match:
        return match.group(1)
    return guid or link


class FreelancerAdapter(SourceAdapter):
    key = "freelancer"
    label = "Freelancer.com"
    kind = "rss"

    def fetch(self, *, limit: int | None = None) -> FetchResult:
        feed_url = self.cfg.get("feed_url") or "https://www.freelancer.com/rss.xml"
        max_items = int(limit or self.cfg.get("limit") or 50)
        allow_ai = bool(self.cfg.get("allow_external_ai", False))
        content = fetch_feed_bytes(feed_url, timeout=self.settings.http_timeout, retries=self.settings.http_retries)
        parsed = parse_feed(content)
        if not parsed.entries:
            raise SourceHTTPError("Лента Freelancer.com не содержит публикаций.")
        posts = []
        seen: set[str] = set()
        for entry in parsed.entries[:max_items]:
            post = entry_to_post(
                entry,
                source=self.key,
                source_label=self.label,
                is_order_listing=True,
                allow_external_ai=allow_ai,
                external_id_fn=_freelancer_external_id,
            )
            if post and post.external_id not in seen:
                seen.add(post.external_id)
                posts.append(post)
        return FetchResult(
            source=self.key,
            posts=posts,
            status="ok",
            raw_count=len(parsed.entries),
            notes=[f"Официальная RSS-лента новых проектов Freelancer.com: получено {len(posts)} из {len(parsed.entries)} записей."],
        )
