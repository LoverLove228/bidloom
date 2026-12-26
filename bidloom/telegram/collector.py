"""Collect Telegram messages for a source, filter by dictionary/heuristics and track the ledger.

Used by both TelegramAdapter (main search pipeline) and TelegramService (UI check/history scan).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import timedelta

from ..config import Settings
from ..db import Database
from ..models import RawPost
from ..sources.base import BROWSER_UA, SourceHTTPError, http_get_text
from ..utils import normalize_text, truncate, utcnow
from .filter import MIN_MESSAGE_LENGTH, evaluate_telegram_message
from .gateway import (
    TelegramAccessError,
    TelegramError,
    TelegramFloodWait,
    TelegramGateway,
    TelegramMessageData,
)
from .links import telegram_message_url
from .store import TelegramSource, TelegramSourceStore, ensure_default_keywords, list_keywords

logger = logging.getLogger(__name__)


@dataclass
class SourceCollectResult:
    source_id: int
    source_name: str
    status: str  # ok | no_access | error | flood_wait | unavailable
    posts: list[RawPost] = field(default_factory=list)
    fetched: int = 0
    skipped_existing: int = 0
    skipped_irrelevant: int = 0
    candidates: int = 0
    message: str = ""
    error: str | None = None
    title: str = ""
    kind: str = "unknown"
    flood_wait_seconds: int = 0
    comments_checked: int = 0
    author_comments: int = 0

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def fetch_public_preview_messages(username: str, *, limit: int = 25, timeout: float = 10.0) -> tuple[list[TelegramMessageData], str]:
    """t.me/s/<username> public web preview -> normalized messages. Only for public channels."""
    from ..sources.telegram_source import parse_public_preview  # lazy to avoid a circular import

    html = http_get_text(
        f"https://t.me/s/{username}",
        headers={"User-Agent": BROWSER_UA, "Accept": "text/html,application/xhtml+xml"},
        timeout=timeout,
        retries=1,
    )
    posts, title = parse_public_preview(html, username=username, limit=limit)
    if not posts and "tgme_channel_info" not in html and "tgme_widget_message" not in html:
        raise SourceHTTPError(
            "Публичное веб-превью t.me/s/ недоступно: канал не найден, закрыт или это группа "
            "(для групп и приватных бесед нужен авторизованный Telethon)."
        )
    messages: list[TelegramMessageData] = []
    for post in posts:
        data_post = str(post.raw.get("data_post") or "")
        tail = data_post.rsplit("/", 1)[-1]
        if not tail.isdigit():
            continue
        messages.append(
            TelegramMessageData(
                message_id=int(tail),
                text=post.body,
                date=post.published_at,
                chat_title=title,
                chat_username=username,
                chat_kind="channel",
                sender_name=title,
                link=post.url or telegram_message_url(username, int(tail)),
                is_broadcast=True,
            )
        )
    return messages, title


class TelegramCollector:
    def __init__(self, repo: Database, settings: Settings, *, gateway: TelegramGateway | None = None):
        self.repo = repo
        self.settings = settings
        self.gateway = gateway
        self.store = TelegramSourceStore(repo)

    def _build_post(
        self,
        source: TelegramSource,
        message: TelegramMessageData,
        text: str,
        *,
        title: str,
        kind: str,
        actual_username: str | None,
        used_via: str,
        keyword_hits: list[str],
        filter_reason: str,
    ) -> RawPost:
        internal_id = message.internal_id or source.internal_id
        handle = actual_username or (f"c{abs(int(internal_id))}" if internal_id is not None else source.handle)
        link = message.link or telegram_message_url(actual_username, message.message_id, internal_chat_id=internal_id)
        # Prefer the first meaningful line (skip hashtag-only lines like "#ищу").
        title_line = ""
        for raw_line in text.splitlines():
            line = re.sub(r"^[#*_>\-\s]+", "", raw_line).strip()
            if not line:
                continue
            remainder = re.sub(r"#[\w\u0400-\u04FF]+", "", line).strip(" ,.;:-")
            if len(remainder) >= 8:
                title_line = line
                break
        if not title_line:
            title_line = next((line.strip() for line in text.splitlines() if line.strip()), text)
        clean_title = truncate(title_line, 110)
        chat_title = title or message.chat_title or source.display_name
        raw = {
            "telegram_source_id": source.id,
            "message_id": message.message_id,
            "via": used_via,
            "chat_title": chat_title,
            "chat_username": actual_username,
            "chat_kind": kind or message.chat_kind or "unknown",
            "chat_id": message.chat_id,
            "internal_id": internal_id,
            "keyword_hits": keyword_hits,
            "filter_reason": filter_reason,
            "views": message.views,
        }
        sender_username = None if message.is_broadcast else message.sender_username
        sender_url = None if message.is_broadcast else message.sender_url
        return RawPost(
            source="telegram",
            source_label="Telegram",
            external_id=f"{handle}/{message.message_id}",
            url=link,
            title=clean_title,
            body=text,
            published_at=message.date,
            author_name=message.sender_name or chat_title,
            author_username=sender_username,
            author_url=sender_url,
            community=chat_title,
            is_order_listing=False,
            allow_external_ai=True,
            raw=raw,
        )

    def collect_source(
        self,
        source: TelegramSource,
        *,
        limit: int | None = None,
        force_history: bool = False,
        keywords: list[dict] | None = None,
        via: str = "auto",
    ) -> SourceCollectResult:
        """Fetch one source and return new relevant RawPosts.

        force_history=True re-reads the configured history window (ledger prevents duplicates).
        Otherwise: first scan reads history_days, later scans read only messages newer than last_message_id.
        """
        limit_per = max(1, min(1000, int(limit or self.settings.telegram_limit_per_source or 200)))
        history_days = max(1, int(self.settings.telegram_history_days or 30))
        since = utcnow() - timedelta(days=history_days)
        if keywords is None:
            ensure_default_keywords(self.repo)
            keywords = list_keywords(self.repo, enabled_only=True)

        messages: list[TelegramMessageData] = []
        used_via = ""
        title = source.title
        kind = source.kind
        actual_username = source.username

        use_gateway = self.gateway is not None and via in {"auto", "telethon"}
        preview_allowed = via in {"auto", "preview"} and bool(source.username)

        if use_gateway:
            if force_history or not source.last_message_id:
                min_id, offset_date = 0, since
            else:
                min_id, offset_date = int(source.last_message_id), None
            try:
                messages = self.gateway.fetch_messages(source, limit=limit_per, min_id=min_id, since=offset_date)
                used_via = "telethon"
            except TelegramFloodWait as exc:
                err = str(exc)
                self.store.record_check(source.id, status="flood_wait", error=err, success=False)
                return SourceCollectResult(source.id, source.display_name, "flood_wait", error=err, message=err, flood_wait_seconds=exc.wait_seconds)
            except TelegramError as exc:
                status = "no_access" if isinstance(exc, TelegramAccessError) else "error"
                err = str(exc)
                self.store.record_check(source.id, status=status, error=err, success=False)
                return SourceCollectResult(source.id, source.display_name, status, error=err, message=err)
        elif preview_allowed:
            try:
                messages, title = fetch_public_preview_messages(
                    source.username or "", limit=limit_per, timeout=min(10.0, float(self.settings.public_preview_timeout))
                )
                used_via = "public_preview"
                kind = "channel"
            except SourceHTTPError as exc:
                err = str(exc)
                if "Сетевая ошибка" in err:
                    err += (
                        " Веб-превью t.me недоступно из этой сети. Для чтения публичных каналов и групп "
                        "настройте Telethon (вкладка «Подключение Telegram»)."
                    )
                self.store.record_check(source.id, status="error", error=err, success=False)
                return SourceCollectResult(source.id, source.display_name, "error", error=err, message=err)
        else:
            err = (
                "Нужен авторизованный Telethon: чтение этой беседы недоступно через публичное веб-превью. "
                "Выполните вход на вкладке «Подключение Telegram»."
            )
            self.store.record_check(source.id, status="no_access", error=err, success=False)
            return SourceCollectResult(source.id, source.display_name, "no_access", error=err, message=err)

        if messages:
            first = messages[0]
            title = first.chat_title or title
            if first.chat_kind in {"channel", "group"}:
                kind = first.chat_kind
            if first.chat_username:
                actual_username = first.chat_username

        processed = self.store.processed_ids(source.id, [m.message_id for m in messages])
        skipped_existing = 0
        skipped_irrelevant = 0
        posts: list[RawPost] = []
        safe_last_id = source.last_message_id
        tg_cfg = {}
        try:
            tg_cfg = self.settings.source_cfg("telegram") or {}
        except Exception:
            tg_cfg = {}
        include_comments = bool(tg_cfg.get("include_author_comments", True))
        comments_checked = 0
        author_comments = 0
        comments_note = ""
        comments_stopped = False
        comments_limit = 5

        for message in sorted(messages, key=lambda m: m.message_id):
            if message.message_id in processed:
                skipped_existing += 1
                safe_last_id = max(safe_last_id, message.message_id)
                continue
            text = normalize_text(message.text)
            if len(text) < MIN_MESSAGE_LENGTH:
                self.store.mark_message(source.id, message.message_id, matched=False)
                skipped_irrelevant += 1
                safe_last_id = max(safe_last_id, message.message_id)
                continue
            relevant, keyword_hits, reason = evaluate_telegram_message(text, keywords)
            if not relevant:
                self.store.mark_message(source.id, message.message_id, matched=False)
                skipped_irrelevant += 1
                safe_last_id = max(safe_last_id, message.message_id)
                continue
            # Comments (Telethon only, groups): append the author's OWN comments so
            # a contact the buyer posts in reply to their ad is extracted too.
            msg_kind = kind or message.chat_kind
            if (
                include_comments
                and used_via == "telethon"
                and self.gateway is not None
                and not comments_stopped
                and comments_checked < comments_limit
                and message.sender_id is not None
                and msg_kind == "group"
                and hasattr(self.gateway, "fetch_author_comments")
            ):
                try:
                    extra = self.gateway.fetch_author_comments(
                        source, message.message_id, author_id=int(message.sender_id), limit=10
                    )
                    comments_checked += 1
                    cleaned = [normalize_text(item) for item in (extra or [])]
                    cleaned = [item for item in cleaned if len(item) >= MIN_MESSAGE_LENGTH]
                    if cleaned:
                        author_comments += len(cleaned)
                        text = text + "\n\n" + "\n".join(f"Комментарий автора: {item}" for item in cleaned)
                except TelegramFloodWait as exc:
                    comments_stopped = True
                    comments_note = f"; комментарии приостановлены (FloodWait {exc.wait_seconds} с)"
                except TelegramError:
                    comments_checked += 1
            posts.append(
                self._build_post(
                    source, message, text, title=title, kind=kind, actual_username=actual_username,
                    used_via=used_via, keyword_hits=keyword_hits, filter_reason=reason,
                )
            )

        pending = len(posts)
        # Advance last_message_id only when no candidate is waiting to be ingested;
        # otherwise the next scan would skip it. Pipeline marks processed messages in the ledger.
        advance_to = safe_last_id if (pending == 0 or safe_last_id == source.last_message_id) else source.last_message_id
        self.store.record_scan(
            source.id,
            processed_delta=skipped_irrelevant,
            matched_delta=0,
            last_message_id=advance_to,
            status="ok",
            error=None,
            title=title,
            kind=kind,
        )
        if actual_username and actual_username != source.username:
            try:
                self.store.update_source(source.id, username=actual_username)
            except Exception:
                pass
        parts = [
            f"получено сообщений: {len(messages)}",
            f"уже обработано: {skipped_existing}",
            f"отфильтровано: {skipped_irrelevant}",
            f"новых кандидатов: {pending}",
        ]
        if comments_checked:
            parts.append(f"проверено комментариев у сообщений: {comments_checked}, комментариев автора: {author_comments}")
        summary_message = ", ".join(parts) + comments_note
        return SourceCollectResult(
            source_id=source.id,
            source_name=title or source.display_name,
            status="ok",
            posts=posts,
            fetched=len(messages),
            skipped_existing=skipped_existing,
            skipped_irrelevant=skipped_irrelevant,
            candidates=pending,
            message=summary_message,
            title=title or source.title,
            kind=kind,
            comments_checked=comments_checked,
            author_comments=author_comments,
        )
