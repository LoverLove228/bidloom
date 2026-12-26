"""Discovery of new public Telegram sources.

Telegram has no universal search over all chats. This module only gathers
CANDIDATES from:
  * chats/dialogs the authorized account already has lawful access to
    (Telethon iter_dialogs; nothing is joined automatically);
  * public mentions (@username / t.me links) in already saved Telegram messages;
  * public web search results (Bing RSS) limited to t.me links;
  * user-provided catalog pages (URLs in config/sources.json → telegram.discovery.catalog_urls);
  * manual lists / TXT / CSV imports.

Every candidate must be verified (accessibility + readability + relevance) before
it is added to the monitored sources. Nothing is added automatically.

`evaluate_source_quality` is the quality gate applied to a source before it is
recommended/added: access, readability, real order posts, source volume and
audience size are scored separately from the lead score.
"""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qs, urlsplit

import feedparser
from bs4 import BeautifulSoup

from ..config import Settings
from ..db import Database
from ..sources.base import BROWSER_UA, RobotsChecker, SourceHTTPError, http_request
from ..utils import clean_html, normalize_text
from .filter import MIN_MESSAGE_LENGTH, evaluate_telegram_message
from .links import clean_username, parse_telegram_link

BING_RSS_URL = "https://www.bing.com/search"

DEFAULT_WEB_QUERIES = [
    'site:t.me "ищу разработчика"',
    'site:t.me "#ищу"',
    'site:t.me "нужен Telegram-бот"',
    'site:t.me "нужен сайт"',
    'site:telegram.me "ищу исполнителя"',
    'site:t.me "looking for a developer"',
]

_TME_LINK_RE = re.compile(
    r"(?:https?://)?(?:t\.me|telegram\.me)/(?:s/)?([A-Za-z][A-Za-z0-9_]{4,31})(?:[/?#][^\s<>\"')\]]*)?",
    re.IGNORECASE,
)
_MENTION_RE = re.compile(r"(?<![\w@/])@([A-Za-z][A-Za-z0-9_]{4,31})\b")
_SKIP_NAMES = {
    "joinchat", "share", "proxy", "socks", "addstickers", "addlist", "addemoji", "addtheme",
    "setlanguage", "confirmphone", "login", "invoice", "boost", "contact", "botfather", "spambot",
    "username", "user", "giftcode", "channel", "durov", "telegram", "premium", "wallet",
}


@dataclass
class Candidate:
    value: str  # @username or t.me link
    origin: str  # mentions | web | catalog | manual
    detail: str = ""
    mentions: int = 1

    @property
    def key(self) -> str:
        return self.value.lower()


def _is_candidate_username(name: str) -> bool:
    cleaned = clean_username(name)
    if not cleaned:
        return False
    low = cleaned.lower()
    if low in _SKIP_NAMES or low.endswith("bot"):
        return False
    return True


def extract_usernames_from_text(text: str) -> list[str]:
    """Public channel/group usernames mentioned in text (t.me links and @mentions)."""
    found: list[str] = []
    seen: set[str] = set()
    for match in _TME_LINK_RE.finditer(text or ""):
        name = match.group(1)
        if _is_candidate_username(name) and name.lower() not in seen:
            seen.add(name.lower())
            found.append(name)
    for match in _MENTION_RE.finditer(text or ""):
        name = match.group(1)
        if _is_candidate_username(name) and name.lower() not in seen:
            seen.add(name.lower())
            found.append(name)
    return found


def candidates_from_text(text: str, *, origin: str = "manual", detail: str = "") -> list[Candidate]:
    """Parse a user list: one link/username per line (optionally with a title after comma/semicolon)."""
    out: list[Candidate] = []
    seen: set[str] = set()
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", "//")):
            continue
        parts = [p.strip() for p in re.split(r"[;,]", line) if p.strip()]
        parsed: Candidate | None = None
        for part in parts or [line]:
            link = parse_telegram_link(part)
            if link.kind == "public" and link.username:
                parsed = Candidate(value=f"@{link.username}", origin=origin, detail=detail)
                break
            if link.kind == "invite" and link.invite_hash:
                parsed = Candidate(value=f"https://t.me/+{link.invite_hash}", origin=origin, detail=detail)
                break
            if link.kind == "private" and link.internal_chat_id:
                parsed = Candidate(value=link.canonical_link or part, origin=origin, detail=detail)
                break
            names = extract_usernames_from_text(part)
            if names:
                parsed = Candidate(value=f"@{names[0]}", origin=origin, detail=detail)
                break
        if parsed and parsed.key not in seen:
            seen.add(parsed.key)
            out.append(parsed)
    return out


QUALITY_LABELS = {
    "recommended": "рекомендуется",
    "review": "требует проверки",
    "weak": "слабый источник",
    "unsuitable": "не подходит",
}


def evaluate_source_quality(
    texts: list[Any],
    keywords: list[dict[str, Any]] | None,
    *,
    kind: str = "unknown",
    participants_count: int | None = None,
    accessible: bool = True,
    readable: bool = True,
) -> dict[str, Any]:
    """Quality gate for a Telegram source before adding/monitoring it.

    Checks (in this order): access, readability, real order posts among the
    sampled messages, sample volume and audience size. Never guesses: empty or
    tiny samples can only reach "review", and 5+ non-relevant messages make the
    source "unsuitable".
    """
    cleaned: list[str] = []
    for item in texts or []:
        if isinstance(item, dict):
            raw = item.get("text") if item.get("text") is not None else item.get("message")
        else:
            raw = getattr(item, "text", item)
        value = normalize_text(str(raw or ""))
        if len(value) >= MIN_MESSAGE_LENGTH:
            cleaned.append(value)
    checked = len(cleaned)
    relevant = sum(1 for value in cleaned if evaluate_telegram_message(value, keywords or [])[0])
    ratio = round(relevant / checked, 3) if checked else None
    audience: int | None
    try:
        audience = int(participants_count) if participants_count is not None else None
    except (TypeError, ValueError):
        audience = None
    if audience is None:
        audience_score = 0.35
    elif audience >= 1000:
        audience_score = 1.0
    elif audience >= 200:
        audience_score = 0.8
    elif audience >= 30:
        audience_score = 0.5
    else:
        audience_score = 0.15

    reasons: list[str] = []
    if not accessible:
        score, verdict = 0.0, "unsuitable"
        reasons.append("Беседа недоступна аккаунту — добавить или читать её нельзя.")
    elif not readable:
        score, verdict = 0.0, "unsuitable"
        reasons.append("Чтение сообщений недоступно (нет доступа к истории).")
    elif checked == 0:
        score, verdict = 20.0, "review"
        reasons.append("Сообщений для оценки нет — новый или пустой источник.")
    else:
        ratio_eff = min(1.0, relevant / max(1.0, min(float(checked), 10.0)))
        volume_eff = min(1.0, checked / 10.0)
        score = round(100.0 * (0.6 * ratio_eff + 0.2 * volume_eff + 0.2 * audience_score), 1)
        if relevant == 0 and checked >= 5:
            verdict = "unsuitable"
            reasons.append(f"Среди {checked} сообщений нет ни одного объявления с заказом.")
        elif relevant == 0:
            verdict = "weak"
            reasons.append("В выборке нет объявлений с заказом — проверьте больше сообщений.")
        elif relevant >= 2 and (ratio or 0.0) >= 0.25:
            verdict = "recommended"
            reasons.append(f"Релевантных объявлений: {relevant} из {checked} — источник регулярно публикует заказы.")
        else:
            verdict = "review"
            reasons.append(f"Найдено релевантных объявлений: {relevant} из {checked} — нужна проверка на истории.")
        if audience is None:
            reasons.append("Размер аудитории неизвестен.")
        elif audience < 30:
            reasons.append(f"Небольшая аудитория ({audience}) — мало потенциальных заказчиков.")
        else:
            reasons.append(f"Аудитория: {audience}.")
        if kind == "channel":
            reasons.append("Канал: писать автору можно только при указанном @username/email/форме.")
        elif kind == "group":
            reasons.append("Группа: автор доступен по username или ответом в чате.")

    return {
        "score": float(score),
        "verdict": verdict,
        "verdict_label": QUALITY_LABELS.get(verdict, verdict),
        "reasons": reasons,
        "messages_checked": checked,
        "relevant": relevant,
        "relevance_score": ratio,
        "audience": audience,
        "kind": kind,
    }


def candidates_from_dialogs(dialogs: list[dict[str, Any]]) -> list[Candidate]:
    """Turn accessible account dialogs (channels/groups only) into candidates."""
    out: list[Candidate] = []
    seen: set[str] = set()
    kind_labels = {"channel": "канал", "group": "группа"}
    for item in dialogs or []:
        if not isinstance(item, dict):
            continue
        username = clean_username(item.get("username"))
        internal = item.get("internal_id") if item.get("internal_id") is not None else item.get("chat_id")
        if username:
            value = f"@{username}"
        elif internal is not None:
            try:
                value = f"https://t.me/c/{abs(int(internal))}"
            except (TypeError, ValueError):
                continue
        else:
            continue
        key = value.lower()
        if key in seen:
            continue
        seen.add(key)
        title = str(item.get("title") or "").strip()
        kind = str(item.get("kind") or "unknown")
        members = item.get("participants_count")
        parts = [part for part in (
            title,
            kind_labels.get(kind, kind),
            f"участников: {members}" if members is not None else "",
        ) if part]
        detail = "Доступная беседа аккаунта" + (" · " + " · ".join(parts) if parts else "")
        out.append(Candidate(value=value, origin="dialogs", detail=detail[:160], mentions=1))
    return out


def candidates_from_saved_messages(repo: Database, *, limit: int = 400) -> list[Candidate]:
    """Mentions of public channels/groups inside already collected Telegram messages."""
    try:
        with repo.connect() as conn:
            rows = conn.execute(
                "SELECT body, community FROM posts WHERE source = 'telegram' ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
    except Exception:
        return []
    counts: dict[str, int] = {}
    names: dict[str, str] = {}
    for row in rows:
        for name in extract_usernames_from_text(row["body"] or ""):
            key = name.lower()
            counts[key] = counts.get(key, 0) + 1
            names.setdefault(key, name)
    return [
        Candidate(value=f"@{names[key]}", origin="mentions", detail="Упоминание в сохранённых сообщениях", mentions=count)
        for key, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]


def _decode_bing_link(url: str) -> str:
    """Bing sometimes wraps result links into /ck/a?...&u=a1<base64url>."""
    try:
        parts = urlsplit(url)
        if "bing.com" not in (parts.hostname or "").lower():
            return url
        values = parse_qs(parts.query).get("u", [])
        if not values:
            return url
        raw = values[0]
        if raw.startswith("a1"):
            raw = raw[2:]
        padded = raw + "=" * (-len(raw) % 4)
        decoded = base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8", errors="replace")
        return decoded if decoded.startswith("http") else url
    except Exception:
        return url


def default_web_queries(settings: Settings) -> list[str]:
    cfg = settings.source_cfg("telegram").get("discovery") or {}
    queries = cfg.get("web_queries") if isinstance(cfg, dict) else None
    if isinstance(queries, list) and queries:
        return [str(q) for q in queries if str(q).strip()][:12]
    return list(DEFAULT_WEB_QUERIES)


def default_catalog_urls(settings: Settings) -> list[str]:
    cfg = settings.source_cfg("telegram").get("discovery") or {}
    urls = cfg.get("catalog_urls") if isinstance(cfg, dict) else None
    if isinstance(urls, list):
        return [str(u) for u in urls if str(u).startswith(("http://", "https://"))][:10]
    return []


def candidates_from_web(settings: Settings, queries: list[str] | None = None, *, limit_per_query: int = 10) -> tuple[list[Candidate], list[str]]:
    """Search Bing RSS for public t.me links. Never bypasses CAPTCHA/blocks."""
    queries = queries or default_web_queries(settings)
    out: list[Candidate] = []
    errors: list[str] = []
    seen: set[str] = set()
    for idx, query in enumerate(queries[:12]):
        setlang = "ru" if re.search(r"[А-Яа-яЁё]", query) else "en"
        try:
            response = http_request(
                "GET", BING_RSS_URL,
                params={"format": "rss", "q": query, "setlang": setlang},
                headers={"User-Agent": BROWSER_UA, "Accept": "application/rss+xml, application/xml;q=0.9, */*;q=0.5"},
                timeout=settings.http_timeout, retries=1,
            )
        except SourceHTTPError as exc:
            errors.append(f"«{query}»: {exc}")
            continue
        if not response.content.lstrip().startswith((b"<?xml", b"<rss")):
            errors.append(f"«{query}»: поиск вернул не RSS (возможна CAPTCHA/блокировка); обход не выполняется.")
            continue
        parsed = feedparser.parse(response.content)
        for entry in parsed.entries[:limit_per_query]:
            link = _decode_bing_link(str(entry.get("link") or ""))
            title = normalize_text(clean_html(str(entry.get("title") or "")))
            summary = normalize_text(clean_html(str(entry.get("description") or entry.get("summary") or "")))
            blob = f"{link}\n{title}\n{summary}"
            # Only accept results pointing to Telegram or explicitly mentioning t.me links.
            if "t.me/" not in blob.lower() and "telegram.me/" not in blob.lower():
                continue
            for name in extract_usernames_from_text(blob):
                key = name.lower()
                if key in seen:
                    continue
                seen.add(key)
                out.append(Candidate(value=f"@{name}", origin="web", detail=f"Веб-поиск: {query}", mentions=1))
        if idx < len(queries) - 1:
            try:
                import time

                time.sleep(1.1)
            except Exception:
                pass
    return out, errors


def candidates_from_catalogs(settings: Settings, urls: list[str] | None = None) -> tuple[list[Candidate], list[str]]:
    """Extract t.me links from user-configured public catalog pages."""
    urls = urls or default_catalog_urls(settings)
    out: list[Candidate] = []
    errors: list[str] = []
    seen: set[str] = set()
    robots = RobotsChecker(enabled=bool(settings.respect_robots_txt), timeout=min(10.0, float(settings.http_timeout)))
    for url in urls[:10]:
        if not robots.allowed(url):
            errors.append(f"{url}: каталог запрещён в robots.txt — пропущен.")
            continue
        try:
            response = http_request(
                "GET", url,
                headers={"User-Agent": BROWSER_UA, "Accept": "text/html,application/xhtml+xml"},
                timeout=min(25.0, float(settings.http_timeout)), retries=1,
            )
        except SourceHTTPError as exc:
            errors.append(f"{url}: {exc}")
            continue
        soup = BeautifulSoup(response.text, "html.parser")
        names: list[str] = []
        for anchor in soup.find_all("a", href=True):
            href = str(anchor.get("href") or "")
            if "t.me/" in href.lower() or "telegram.me/" in href.lower():
                names.extend(extract_usernames_from_text(href))
        names.extend(extract_usernames_from_text(response.text))
        for name in names:
            key = name.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(Candidate(value=f"@{name}", origin="catalog", detail=f"Каталог: {url}", mentions=1))
    return out, errors


def merge_candidates(*groups: list[Candidate]) -> list[Candidate]:
    merged: dict[str, Candidate] = {}
    for group in groups:
        for cand in group:
            key = cand.key
            if key in merged:
                merged[key].mentions += cand.mentions
                if cand.detail and cand.detail not in merged[key].detail:
                    merged[key].detail = (merged[key].detail + " · " + cand.detail).strip(" ·")[:160]
            else:
                merged[key] = Candidate(value=cand.value, origin=cand.origin, detail=cand.detail, mentions=cand.mentions)
    return sorted(merged.values(), key=lambda c: (-c.mentions, c.value.lower()))
