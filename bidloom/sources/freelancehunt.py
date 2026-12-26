"""Freelancehunt adapter — reads the official public projects RSS feed.

Freelancehunt's robots.txt / content signals restrict general crawling and AI
training. The adapter therefore only downloads the officially published RSS
feed, stores links to originals, and does not crawl project pages. External LLM
processing is disabled for this source by default (allow_external_ai=false).
"""

from __future__ import annotations

import re

from ..models import FetchResult
from .base import SourceAdapter, SourceHTTPError
from .rss_common import entry_to_post, fetch_feed_bytes, parse_feed

_FH_ID_RE = re.compile(r"/project/[^/]+/(\d+)\.html", re.IGNORECASE)


def _fh_external_id(link: str, entry) -> str:
    match = _FH_ID_RE.search(link)
    if match:
        return match.group(1)
    return str(entry.get("id") or link)


class FreelancehuntAdapter(SourceAdapter):
    key = "freelancehunt"
    label = "Freelancehunt"
    kind = "rss"

    def fetch(self, *, limit: int | None = None) -> FetchResult:
        feed_url = self.cfg.get("feed_url") or "https://freelancehunt.com/projects.rss"
        max_items = int(limit or self.cfg.get("limit") or 50)
        allow_ai = bool(self.cfg.get("allow_external_ai", False))
        content = fetch_feed_bytes(feed_url, timeout=self.settings.http_timeout, retries=self.settings.http_retries)
        parsed = parse_feed(content)
        if not parsed.entries:
            raise SourceHTTPError("Лента Freelancehunt не содержит публикаций.")
        posts = []
        seen: set[str] = set()
        for entry in parsed.entries[:max_items]:
            post = entry_to_post(
                entry,
                source=self.key,
                source_label=self.label,
                is_order_listing=True,
                allow_external_ai=allow_ai,
                external_id_fn=_fh_external_id,
            )
            if post and post.external_id not in seen:
                seen.add(post.external_id)
                posts.append(post)
        return FetchResult(
            source=self.key,
            posts=posts,
            status="ok",
            raw_count=len(parsed.entries),
            notes=[f"Официальная RSS-лента проектов Freelancehunt: получено {len(posts)} из {len(parsed.entries)} записей."],
        )
