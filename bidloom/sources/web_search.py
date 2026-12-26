"""Experimental web-search adapter using Bing RSS results.

Disabled by default. Bing's RSS endpoint is public, but in practice it often
ignores exact-phrase operators and returns generic pages, so this adapter is a
supplementary discovery channel, not a primary lead source. It only reads the
RSS results and never fetches or bypasses result pages / CAPTCHAs.
"""

from __future__ import annotations

import hashlib
import re
import time
from typing import Any

import feedparser

from ..models import FetchResult, RawPost
from ..utils import clean_html, detect_language, normalize_text, truncate
from .base import BROWSER_UA, SourceAdapter, SourceHTTPError, http_request, parse_date

BING_RSS_URL = "https://www.bing.com/search"


def parse_bing_rss(content: bytes, *, query: str, limit: int = 8) -> list[RawPost]:
    parsed = feedparser.parse(content)
    posts: list[RawPost] = []
    for entry in parsed.entries[:limit]:
        link = str(entry.get("link") or "").strip()
        if not link.startswith(("http://", "https://")):
            continue
        title = normalize_text(clean_html(str(entry.get("title") or "")))[:300]
        body = normalize_text(clean_html(str(entry.get("description") or entry.get("summary") or "")))[:2000]
        if not title and not body:
            continue
        digest = hashlib.sha1(link.encode("utf-8")).hexdigest()[:16]
        published = None
        if entry.get("published_parsed"):
            try:
                from datetime import UTC, datetime

                published = datetime(*entry.published_parsed[:6], tzinfo=UTC)
            except (TypeError, ValueError):
                published = parse_date(entry.get("published"))
        posts.append(
            RawPost(
                source="web_search",
                source_label="Веб-поиск (Bing RSS)",
                external_id=f"bing:{digest}",
                url=link,
                title=title,
                body=body,
                published_at=published,
                community=f"Поисковый запрос: {query}",
                is_order_listing=False,
                raw={"query": query, "via": "bing_rss"},
            )
        )
    return posts


class WebSearchAdapter(SourceAdapter):
    key = "web_search"
    label = "Веб-поиск (Bing RSS)"
    kind = "web_search"

    def fetch(self, *, limit: int | None = None) -> FetchResult:
        queries = [str(q) for q in (self.cfg.get("queries") or [])]
        if not queries:
            raise SourceHTTPError("Поисковые запросы не настроены (config/sources.json → web_search.queries).")
        per_query = int(limit or self.cfg.get("limit_per_query") or 8)
        lang = str(self.cfg.get("language") or "ru")
        posts: list[RawPost] = []
        seen: set[str] = set()
        errors: list[str] = []
        raw_count = 0
        ok_queries = 0
        for idx, query in enumerate(queries):
            setlang = "ru" if re.search(r"[А-Яа-яЁё]", query) else "en"
            try:
                response = http_request(
                    "GET",
                    BING_RSS_URL,
                    params={"format": "rss", "q": query, "setlang": setlang},
                    headers={"User-Agent": BROWSER_UA, "Accept": "application/rss+xml, application/xml;q=0.9, */*;q=0.5"},
                    timeout=self.settings.http_timeout,
                    retries=self.settings.http_retries,
                )
            except SourceHTTPError as exc:
                errors.append(f"«{query}»: {exc}")
                continue
            if not response.content.lstrip().startswith((b"<?xml", b"<rss")):
                errors.append(f"«{query}»: Bing вернул не RSS (возможна CAPTCHA/блокировка); обход не выполняется.")
                continue
            ok_queries += 1
            items = parse_bing_rss(response.content, query=query, limit=per_query)
            raw_count += len(items)
            for post in items:
                if post.url not in seen:
                    seen.add(post.url)
                    posts.append(post)
            if idx < len(queries) - 1:
                time.sleep(1.2)
        if ok_queries == 0:
            raise SourceHTTPError("; ".join(errors) or "Bing RSS недоступен.")
        return FetchResult(
            source=self.key,
            posts=posts,
            status="ok" if not errors else "partial",
            error="; ".join(errors) if errors else None,
            raw_count=raw_count,
            notes=[f"Bing RSS: успешных запросов {ok_queries} из {len(queries)}, результатов {len(posts)}."] + errors,
        )
