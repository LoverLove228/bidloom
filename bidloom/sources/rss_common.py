"""Shared helpers for public RSS/Atom feed adapters."""

from __future__ import annotations

import calendar
import re
from typing import Any

import feedparser

from ..models import RawPost
from ..utils import clean_html, normalize_text, squeeze
from .base import BROWSER_UA, SourceHTTPError, http_request, parse_date


def fetch_feed_bytes(url: str, *, timeout: float = 25.0, retries: int = 3, headers: dict[str, str] | None = None) -> bytes:
    request_headers = {
        "User-Agent": BROWSER_UA,
        "Accept": "application/rss+xml, application/atom+xml, application/xml;q=0.9, text/xml;q=0.8, */*;q=0.5",
    }
    if headers:
        request_headers.update(headers)
    response = http_request("GET", url, headers=request_headers, timeout=timeout, retries=retries)
    content = response.content
    if not content or len(content.strip()) == 0:
        raise SourceHTTPError("Источник вернул пустой ответ.")
    return content


def parse_feed(content: bytes) -> feedparser.FeedParserDict:
    parsed = feedparser.parse(content)
    if parsed.bozo and not parsed.entries:
        raise SourceHTTPError(f"Не удалось разобрать RSS/Atom: {str(parsed.bozo_exception)[:160]}")
    return parsed


def entry_published(entry: Any):
    parsed = entry.get("published_parsed") or entry.get("updated_parsed") or entry.get("created_parsed")
    if parsed:
        try:
            return parse_date(calendar.timegm(parsed))
        except (ValueError, OverflowError, TypeError):
            pass
    return parse_date(entry.get("published") or entry.get("updated") or entry.get("created"))


def entry_body(entry: Any) -> str:
    for key in ("summary", "description", "content"):
        value = entry.get(key)
        if isinstance(value, list) and value:
            value = value[0].get("value") if isinstance(value[0], dict) else str(value[0])
        if value:
            text = clean_html(str(value))
            if text:
                return text
    return ""


def entry_categories(entry: Any) -> list[str]:
    out: list[str] = []
    for tag in entry.get("tags") or []:
        if isinstance(tag, dict):
            term = tag.get("term") or tag.get("label")
            if term and str(term) not in out:
                out.append(str(term))
    for key in ("category", "categories"):
        value = entry.get(key)
        if isinstance(value, str) and value not in out:
            out.append(value)
    return out


def entry_raw(entry: Any, categories: list[str]) -> dict[str, Any]:
    return {
        "id": str(entry.get("id") or entry.get("guid") or ""),
        "link": str(entry.get("link") or ""),
        "published": str(entry.get("published") or entry.get("updated") or ""),
        "categories": categories[:6],
    }


def entry_to_post(
    entry: Any,
    *,
    source: str,
    source_label: str,
    is_order_listing: bool,
    allow_external_ai: bool = True,
    title_cleanup=None,
    external_id_fn=None,
    id_prefix: str = "",
) -> RawPost | None:
    link = str(entry.get("link") or entry.get("id") or "").strip()
    if not link:
        return None
    title = clean_html(str(entry.get("title") or "")).replace("\n", " ").strip()
    body = entry_body(entry)
    categories = entry_categories(entry)
    external_id = ""
    if external_id_fn:
        external_id = external_id_fn(link, entry) or ""
    if not external_id:
        external_id = str(entry.get("id") or entry.get("guid") or link)
    if title_cleanup:
        title = title_cleanup(title, body, categories)
    # Many feeds duplicate title in description; keep both fields, full_text dedupes.
    if not title and not body:
        return None
    community = categories[0] if categories else None
    raw = entry_raw(entry, categories)
    raw["categories"] = categories
    return RawPost(
        source=source,
        source_label=source_label,
        external_id=f"{id_prefix}{external_id}" if id_prefix else external_id,
        url=link,
        title=normalize_text(title),
        body=normalize_text(body),
        published_at=entry_published(entry),
        author_name=None,
        author_username=None,
        author_url=None,
        community=community,
        is_order_listing=is_order_listing,
        allow_external_ai=allow_external_ai,
        raw=raw,
    )
