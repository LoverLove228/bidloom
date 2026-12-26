"""Telegram adapter.

Two access modes, both limited to PUBLIC sources:
  1. Telethon with official API credentials and an authorized user session.
     Works for public channels and public groups (config: public_channels).
  2. Public web preview https://t.me/s/<username> (no login, latest posts),
     used automatically when Telethon is not configured/authorized.

The adapter never joins chats, never uses invite links, never logs in
automatically and never accesses private groups.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from datetime import timedelta
from typing import Any

from bs4 import BeautifulSoup

from ..models import FetchResult, RawPost
from ..utils import normalize_text, truncate, utcnow
from .base import BROWSER_UA, SourceAdapter, SourceHTTPError, http_get_text, parse_date

logger = logging.getLogger(__name__)

_TITLE_SUFFIX_RE = re.compile(r"\s*[–—-]\s*Telegram\s*$", re.IGNORECASE)


class TelegramAuthRequired(SourceHTTPError):
    pass


def _channel_specs(cfg: dict[str, Any]) -> list[dict[str, str]]:
    raw = cfg.get("public_channels") or []
    specs: list[dict[str, str]] = []
    for item in raw:
        if isinstance(item, str):
            username = item.strip().lstrip("@").strip()
            if username:
                specs.append({"username": username, "label": username})
        elif isinstance(item, dict):
            username = str(item.get("username") or "").strip().lstrip("@").strip()
            if username and "joinchat" not in username.lower() and not username.startswith("+"):
                specs.append({"username": username, "label": str(item.get("label") or username)})
    return specs


def parse_public_preview(html: str, *, username: str, limit: int = 25) -> tuple[list[RawPost], str]:
    """Parse a public t.me/s/<channel> page into posts. Pure function for tests."""
    soup = BeautifulSoup(html, "html.parser")
    og = soup.find("meta", property="og:title")
    channel_title = normalize_text(og.get("content")) if og and og.get("content") else username
    channel_title = _TITLE_SUFFIX_RE.sub("", channel_title).strip() or username
    if channel_title.lower().startswith("telegram:") or "preview" in channel_title.lower():
        channel_title = username
    posts: list[RawPost] = []
    for widget in soup.select(".tgme_widget_message"):
        data_post = str(widget.get("data-post") or "").strip().strip("/")
        text_el = widget.select_one(".tgme_widget_message_text")
        if not text_el:
            continue
        text = normalize_text(text_el.get_text("\n", strip=True))
        # Remove zero-width / reply artifacts.
        if len(text) < 25:
            continue
        time_el = widget.select_one(".tgme_widget_message_date time[datetime], time[datetime]")
        published = parse_date(time_el.get("datetime")) if time_el else None
        if data_post:
            url = f"https://t.me/{data_post}"
            external_id = data_post
        else:
            msg_id = str(widget.get("data-post") or "").replace("/", "_") or str(abs(hash(text)))
            url = f"https://t.me/{username}/{msg_id}"
            external_id = f"{username}/{msg_id}"
        first_line = next((line.strip() for line in text.splitlines() if line.strip()), text)
        first_line = re.sub(r"^[#*_>\-\s]+", "", first_line)
        title = truncate(first_line, 110)
        posts.append(
            RawPost(
                source="telegram",
                source_label="Telegram",
                external_id=external_id,
                url=url,
                title=title,
                body=text,
                published_at=published,
                author_name=channel_title,
                author_username=None,  # channel username is not a personal DM contact
                author_url=None,
                community=channel_title,
                is_order_listing=False,
                raw={"channel": username, "via": "public_preview", "data_post": data_post},
            )
        )
    if limit > 0:
        posts = posts[-limit:]
    return posts, channel_title


class TelegramAdapter(SourceAdapter):
    key = "telegram"
    label = "Telegram"
    kind = "messaging"

    def __init__(self, settings, cfg=None):
        super().__init__(settings, cfg)
        # Set by sources.registry.build_all_adapters when a Database is available.
        # With a repo the adapter reads Telegram sources, keywords and the message
        # ledger from SQLite (v3 Telegram-first workflow); without it the legacy
        # config/sources.json public_channels path is used.
        self.repo = None
        # Optional per-run filters used by TelegramService (single-source history scan).
        self.only_source_ids: set[int] | None = None
        self.force_history: bool = False

    def _telethon_ready(self) -> bool:
        return bool(
            self.settings.telegram_user_configured
            and self.settings.resolved_telegram_session.with_suffix(".session").exists()
        )

    def _fetch_with_store(self, *, limit: int | None = None) -> FetchResult:
        from ..telegram.collector import TelegramCollector
        from ..telegram.gateway import TelegramGateway
        from ..telegram.store import (
            TelegramSourceStore,
            bootstrap_telegram_sources,
            ensure_default_keywords,
            list_keywords,
        )

        store = TelegramSourceStore(self.repo)
        bootstrap_telegram_sources(self.settings, self.repo)
        ensure_default_keywords(self.repo)
        sources = store.list_sources(enabled_only=True)
        if self.only_source_ids is not None:
            sources = [s for s in sources if s.id in self.only_source_ids]
        if not sources:
            message = "Telegram-источники не добавлены. Добавьте публичные каналы или группы в разделе «Telegram-источники»."
            return FetchResult(source=self.key, status="skipped", error=message, notes=[message])

        keywords = list_keywords(self.repo, enabled_only=True)
        gateway = TelegramGateway(self.settings) if self._telethon_ready() else None
        collector = TelegramCollector(self.repo, self.settings, gateway=gateway)
        posts: list[RawPost] = []
        notes: list[str] = []
        errors: list[str] = []
        ok_sources = 0
        fetched_total = 0
        flood = False
        for idx, source in enumerate(sources):
            result = collector.collect_source(source, limit=limit, keywords=keywords, force_history=bool(self.force_history))
            fetched_total += result.fetched
            mode_note = "Telethon" if gateway is not None else "публичное веб-превью"
            if result.status == "ok":
                ok_sources += 1
                posts.extend(result.posts)
                notes.append(f"{result.source_name}: {result.message} ({mode_note})")
            else:
                message = f"{result.source_name}: {result.error or result.message}"
                errors.append(message)
                notes.append(message)
                if result.status == "flood_wait":
                    flood = True
                    notes.append("Обработка Telegram приостановлена из-за FloodWait; ограничение не обходится.")
                    break
                if gateway is None and result.error and "Сетевая ошибка" in result.error:
                    notes.append("Веб-превью t.me недоступно из этой сети — остальные каналы не опрашиваются. Для чтения настройте Telethon.")
                    break
            if idx < len(sources) - 1:
                time.sleep(0.2 if gateway is not None else 0.6)
        if gateway is None:
            notes.insert(
                0,
                "Telethon не настроен или сессия не создана — используется публичное веб-превью t.me/s/ "
                "(только публичные каналы). Для групп и приватных бесед выполните вход в разделе «Telegram-источники» → «Подключение Telegram».",
            )
        if errors and not posts:
            status = "unavailable"
        elif errors:
            status = "partial"
        else:
            status = "ok"
        if flood:
            status = "partial" if posts else "unavailable"
        return FetchResult(
            source=self.key,
            posts=posts,
            status=status,
            error="; ".join(errors) or None,
            raw_count=max(fetched_total, len(posts)),
            notes=[n for n in notes if n],
        )

    def fetch(self, *, limit: int | None = None) -> FetchResult:
        if self.repo is not None:
            return self._fetch_with_store(limit=limit)
        return self._fetch_legacy(limit=limit)

    def _limit(self, limit: int | None) -> int:
        return max(1, min(200, int(limit or self.cfg.get("limit_per_channel") or 25)))

    def _max_age_days(self) -> int:
        return int(self.cfg.get("max_age_days") or 45)

    # --------------------------------------------------------- public preview
    def _fetch_preview(self, *, limit: int | None) -> tuple[list[RawPost], list[str], list[str], int]:
        specs = _channel_specs(self.cfg)
        if not specs:
            raise SourceHTTPError("Не настроены публичные Telegram-каналы (config/sources.json → telegram.public_channels).")
        max_age = int(self.cfg.get("max_age_days") or 45)
        cutoff = utcnow() - timedelta(days=max_age)
        per_channel = self._limit(limit)
        posts: list[RawPost] = []
        seen: set[str] = set()
        notes: list[str] = []
        errors: list[str] = []
        channels_ok = 0
        for idx, spec in enumerate(specs):
            username = spec["username"]
            if not re.fullmatch(r"[A-Za-z0-9_]{3,64}", username):
                errors.append(f"@{username}: некорректное публичное имя (используйте только публичный @username, без invite-ссылок).")
                continue
            url = f"https://t.me/s/{username}"
            try:
                html = http_get_text(
                    url,
                    headers={"User-Agent": BROWSER_UA, "Accept": "text/html,application/xhtml+xml"},
                    timeout=min(10.0, float(self.settings.public_preview_timeout)),
                    retries=1,
                )
            except SourceHTTPError as exc:
                errors.append(f"@{username}: {exc}")
                # A network-level timeout to t.me will almost certainly repeat for
                # every channel; fail fast instead of blocking the whole run.
                if "Сетевая ошибка" in str(exc):
                    errors.append("Веб-превью t.me недоступно из этой сети. Для чтения публичных каналов/групп настройте Telethon (официальный вход) или повторите позже.")
                    break
                continue
            channel_posts, title = parse_public_preview(html, username=username, limit=per_channel)
            if not channel_posts and "tgme_channel_info" not in html and "tgme_widget_message" not in html:
                errors.append(f"@{username}: публичное веб-превью недоступно (канал не найден, закрыт или это группа — для групп нужен Telethon).")
                continue
            channels_ok += 1
            added = 0
            for post in channel_posts:
                if post.published_at and post.published_at < cutoff:
                    continue
                if post.external_id in seen:
                    continue
                seen.add(post.external_id)
                posts.append(post)
                added += 1
            notes.append(f"@{username} ({title}): {added} публикаций из веб-превью")
            if idx < len(specs) - 1:
                time.sleep(0.6)
        return posts, notes, errors, channels_ok

    # -------------------------------------------------------------- Telethon
    async def _fetch_telethon_async(self, *, limit: int | None) -> tuple[list[RawPost], list[str], list[str], int]:
        try:
            from telethon import TelegramClient
            from telethon.tl.types import Channel, User
        except ImportError as exc:  # pragma: no cover
            raise TelegramAuthRequired("Telethon не установлен.") from exc

        settings = self.settings
        session_path = str(settings.resolved_telegram_session)
        client = TelegramClient(
            session_path,
            int(settings.telegram_api_id),
            str(settings.telegram_api_hash),
            connection_retries=2,
            retry_delay=1,
            auto_reconnect=False,
        )
        await client.connect()
        try:
            if not await client.is_user_authorized():
                raise TelegramAuthRequired(
                    "Сессия Telethon не авторизована. Выполните: python scripts/login_telegram.py (официальный вход по коду Telegram)."
                )
            specs = _channel_specs(self.cfg)
            max_age = int(self.cfg.get("max_age_days") or 45)
            cutoff = utcnow() - timedelta(days=max_age)
            per_channel = self._limit(limit)
            posts: list[RawPost] = []
            seen: set[str] = set()
            notes: list[str] = []
            errors: list[str] = []
            channels_ok = 0
            for spec in specs:
                username = spec["username"]
                try:
                    entity = await client.get_entity(username)
                except Exception as exc:
                    errors.append(f"@{username}: не удалось открыть публичный чат/канал ({type(exc).__name__}). Закрытые и приватные чаты не используются.")
                    continue
                title = normalize_text(getattr(entity, "title", None) or username)
                is_broadcast = bool(getattr(entity, "broadcast", False))
                count = 0
                try:
                    async for message in client.iter_messages(entity, limit=per_channel):
                        text = normalize_text(getattr(message, "message", None) or "")
                        if len(text) < 25:
                            continue
                        published = message.date
                        if published and published < cutoff:
                            continue
                        ext_id = f"{username}/{message.id}"
                        if ext_id in seen:
                            continue
                        seen.add(ext_id)
                        author_name: str | None = title
                        author_username: str | None = None
                        author_url: str | None = None
                        if not is_broadcast:
                            try:
                                sender = await message.get_sender()
                            except Exception:
                                sender = None
                            if isinstance(sender, User):
                                full = " ".join(p for p in [getattr(sender, "first_name", None), getattr(sender, "last_name", None)] if p).strip()
                                author_name = full or getattr(sender, "username", None) or title
                                if getattr(sender, "username", None):
                                    author_username = str(sender.username)
                                    author_url = f"https://t.me/{sender.username}"
                            elif isinstance(sender, Channel):
                                author_name = normalize_text(getattr(sender, "title", None) or title)
                        first_line = next((line.strip() for line in text.splitlines() if line.strip()), text)
                        posts.append(
                            RawPost(
                                source="telegram",
                                source_label="Telegram",
                                external_id=ext_id,
                                url=f"https://t.me/{ext_id}",
                                title=truncate(re.sub(r"^[#*_>\-\s]+", "", first_line), 110),
                                body=text,
                                published_at=published,
                                author_name=author_name,
                                author_username=author_username,
                                author_url=author_url,
                                community=title,
                                raw={
                                    "channel": username,
                                    "via": "telethon",
                                    "message_id": message.id,
                                    "is_broadcast": is_broadcast,
                                },
                            )
                        )
                        count += 1
                except Exception as exc:
                    errors.append(f"@{username}: ошибка чтения публичных сообщений ({type(exc).__name__}: {truncate(str(exc), 100)}).")
                    continue
                channels_ok += 1
                notes.append(f"@{username} ({title}): {count} публикаций через Telethon")
            return posts, notes, errors, channels_ok
        finally:
            try:
                await client.disconnect()
            except Exception:
                pass

    def _fetch_telethon(self, *, limit: int | None) -> tuple[list[RawPost], list[str], list[str], int]:
        timeout = max(90.0, self.settings.http_timeout * 3 + self._limit(limit) * len(_channel_specs(self.cfg)) * 0.4)
        try:
            return asyncio.run(asyncio.wait_for(self._fetch_telethon_async(limit=limit), timeout=timeout))
        except TelegramAuthRequired:
            raise
        except asyncio.TimeoutError as exc:
            raise SourceHTTPError(f"Telethon не завершил работу за {timeout:.0f} с.") from exc

    # ------------------------------------------------------- legacy (no repo)
    def _fetch_legacy(self, *, limit: int | None = None) -> FetchResult:
        notes: list[str] = []
        errors: list[str] = []
        posts: list[RawPost] = []
        status = "ok"
        telethon_attempted = False
        telethon_error: str | None = None

        if self.settings.telegram_user_configured and (self.settings.resolved_telegram_session.with_suffix(".session")).exists():
            telethon_attempted = True
            try:
                t_posts, t_notes, t_errors, channels_ok = self._fetch_telethon(limit=limit)
                if channels_ok == 0:
                    telethon_error = "; ".join(t_errors) or "Telethon: ни один публичный канал не удалось прочитать."
                else:
                    status = "ok" if not t_errors else "partial"
                    return FetchResult(
                        source=self.key,
                        posts=t_posts,
                        status=status,
                        error="; ".join(t_errors) or None,
                        raw_count=len(t_posts),
                        notes=[n for n in t_notes + t_errors if n],
                    )
            except TelegramAuthRequired as exc:
                telethon_error = str(exc)
            except SourceHTTPError as exc:
                telethon_error = str(exc)
            except Exception as exc:  # keep fallback alive if Telethon is misconfigured
                telethon_error = f"Telethon: {type(exc).__name__}: {truncate(str(exc), 140)}"

        if telethon_error:
            errors.append(telethon_error)
            notes.append("Telethon недоступен — пробуем публичное веб-превью t.me/s/ (только публичные каналы, последние посты).")

        if not self.cfg.get("public_preview", True):
            if posts:
                return FetchResult(source=self.key, posts=posts, status="partial", error="; ".join(errors) or None, raw_count=len(posts), notes=notes + errors)
            raise SourceHTTPError("; ".join(errors) or "Telegram: нет доступного способа получения (ни Authorized Telethon, ни public preview).")

        p_posts, p_notes, p_errors, channels_ok = self._fetch_preview(limit=limit)
        notes.extend(p_notes)
        errors.extend(p_errors)
        if channels_ok == 0 and not posts:
            raise SourceHTTPError("; ".join(errors) or "Telegram public preview недоступен.")
        if telethon_attempted and telethon_error:
            status = "partial"
        elif p_errors:
            status = "partial"
        else:
            status = "ok"
        if not telethon_attempted and not telethon_error:
            if self.settings.telegram_user_configured:
                notes.insert(0, "Сессия Telethon не создана — используется публичное веб-превью t.me/s/. Для входа: python -m bidloom.cli login-telegram.")
            else:
                notes.insert(0, "Telethon не настроен — используется публичное веб-превью t.me/s/ (без входа в аккаунт).")
        return FetchResult(
            source=self.key,
            posts=p_posts,
            status=status,
            error="; ".join(e for e in errors if e) or None,
            raw_count=len(p_posts),
            notes=[n for n in notes + errors if n],
        )
