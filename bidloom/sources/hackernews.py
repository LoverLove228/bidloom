"""Hacker News adapter via the public Algolia HN Search API.

Docs: https://hn.algolia.com/api — no key required. Only public comments are
fetched; the lead filter distinguishes buyers from sellers/discussions.
"""

from __future__ import annotations

import re
import time
from datetime import timedelta

from ..models import FetchResult, RawPost
from ..utils import clean_html, normalize_text, truncate, utcnow
from .base import API_UA, SourceAdapter, SourceHTTPError, http_get_json, parse_date

HN_SEARCH_URL = "https://hn.algolia.com/api/v1/search_by_date"

# Algolia treats multi-word queries loosely (OR-like). Only comments containing
# at least one buyer-ish / commercial cue are kept as candidates; the AI filter
# then separates real requests from seller posts and discussions.
_HN_CANDIDATE_RE = re.compile(
    r"(?i)(?:"
    r"\blooking\s+for\b|\blooking\s+to\s+hire\b|\bhiring\s+(?:a|an|someone)\b|"
    r"\bseeking\s+(?:a|an|to\s+hire|work)\b|\bwilling\s+to\s+pay\b|\bpaid\s+(?:gig|project|work|task)\b|"
    r"\b(?:i|we)\s+(?:really\s+)?need\s+(?:a|an|some|someone|help|to\s+hire)\b|"
    r"(?:^|[.!?\n])\s*(?:need|want)\s+(?:a|an|some|someone|help|to\s+hire)\b|"
    r"\bbudget\b|\bbounty\b|\bquote\b|\bproposal\b|\bcommission\b|\bcontractor\b|\bfreelancer\b|"
    r"\bdeveloper\s+for\b|\bhelp\s+(?:me|us)\s+(?:build|with|automate|integrate)\b|"
    r"\bcan\s+(?:someone|anyone)\b|\bwho\s+can\s+(?:build|make|develop|help|integrate|automate|create|fix)\b|"
    r"\bavailable\s+for\s+(?:work|hire|freelance)\b"
    r")"
)


class HackerNewsAdapter(SourceAdapter):
    key = "hackernews"
    label = "Hacker News"
    kind = "api"

    def fetch(self, *, limit: int | None = None) -> FetchResult:
        queries = [str(q) for q in (self.cfg.get("queries") or ["freelancer", "looking for a developer"])]
        per_query = int(limit or self.cfg.get("limit_per_query") or 20)
        max_age_days = int(self.cfg.get("max_age_days") or 21)
        since_ts = int((utcnow() - timedelta(days=max_age_days)).timestamp())
        posts: list[RawPost] = []
        seen: set[str] = set()
        notes: list[str] = []
        errors: list[str] = []
        ok_queries = 0
        raw_count = 0
        for index, query in enumerate(queries):
            params = {
                "query": query,
                "tags": "comment",
                "hitsPerPage": min(50, max(per_query * 3, 20)),
                "numericFilters": f"created_at_i>{since_ts}",
            }
            try:
                data = http_get_json(
                    HN_SEARCH_URL,
                    params=params,
                    headers={"User-Agent": API_UA, "Accept": "application/json"},
                    timeout=min(12.0, float(self.settings.http_timeout)),
                    retries=1,
                )
            except SourceHTTPError as exc:
                errors.append(f"«{query}»: {exc}")
                continue
            ok_queries += 1
            hits = data.get("hits") or []
            raw_count += len(hits)
            kept_for_query = 0
            for hit in hits:
                if kept_for_query >= per_query:
                    break
                object_id = str(hit.get("objectID") or "")
                if not object_id or object_id in seen:
                    continue
                text = normalize_text(clean_html(hit.get("comment_text") or ""))
                if len(text) < 25 or not _HN_CANDIDATE_RE.search(text):
                    continue
                author = (hit.get("author") or "").strip() or None
                story_title = normalize_text(hit.get("story_title") or hit.get("title") or "") or "Hacker News"
                first_line = next((line.strip() for line in text.splitlines() if line.strip()), text)
                post = RawPost(
                    source=self.key,
                    source_label=self.label,
                    external_id=object_id,
                    url=f"https://news.ycombinator.com/item?id={object_id}",
                    title=truncate(first_line, 120),
                    body=text,
                    published_at=parse_date(hit.get("created_at_i") or hit.get("created_at")),
                    author_name=author,
                    author_username=author,
                    author_url=f"https://news.ycombinator.com/user?id={author}" if author else None,
                    community=story_title,
                    is_order_listing=False,
                    allow_external_ai=bool(self.cfg.get("allow_external_ai", True)),
                    raw={
                        "objectID": object_id,
                        "story_id": hit.get("story_id"),
                        "story_title": story_title,
                        "query": query,
                        "points": hit.get("points"),
                    },
                )
                seen.add(object_id)
                posts.append(post)
                kept_for_query += 1
            notes.append(f"«{query}»: {len(hits)} просмотрено, {kept_for_query} кандидатов")
            if index < len(queries) - 1:
                time.sleep(0.25)
        if ok_queries == 0:
            raise SourceHTTPError("; ".join(errors) or "HN Algolia API недоступен.")
        status = "ok" if not errors else "partial"
        return FetchResult(
            source=self.key,
            posts=posts,
            status=status,
            error="; ".join(errors) if errors else None,
            raw_count=raw_count,
            notes=notes + errors,
        )
