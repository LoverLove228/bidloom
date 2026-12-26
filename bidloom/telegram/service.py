"""Telegram service for the UI: connection, source checks, link checks, import, history scan."""

from __future__ import annotations

import csv
import io
import logging
from typing import Any, Callable

from ..config import Settings, live_settings
from ..db import Database
from ..utils import normalize_text, truncate, utcnow
from .collector import fetch_public_preview_messages
from .discovery import Candidate, candidates_from_dialogs, evaluate_source_quality
from .filter import MIN_MESSAGE_LENGTH, evaluate_telegram_message
from .gateway import (
    NO_ACCESS_MESSAGE,
    TelegramError,
    TelegramFloodWait,
    TelegramGateway,
    mask_phone,
)
from .links import clean_username, parse_telegram_link, telegram_message_url
from .store import (
    TelegramSource,
    TelegramSourceError,
    TelegramSourceStore,
    bootstrap_telegram_sources,
    ensure_default_keywords,
    list_keywords,
)

logger = logging.getLogger(__name__)

MAX_IMPORT_ROWS = 500


def _decode_upload(content: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


class TelegramService:
    def __init__(
        self,
        repo: Database,
        *,
        settings_loader: Callable[[Database], Settings] = live_settings,
        gateway_factory: Callable[[Settings], TelegramGateway] = TelegramGateway,
    ):
        self.repo = repo
        self._settings_loader = settings_loader
        self._gateway_factory = gateway_factory
        self.store = TelegramSourceStore(repo)

    # ---------------------------------------------------------------- basics
    def settings(self) -> Settings:
        return self._settings_loader(self.repo)

    def gateway(self) -> TelegramGateway:
        return self._gateway_factory(self.settings())

    def ensure_bootstrap(self) -> None:
        settings = self.settings()
        bootstrap_telegram_sources(settings, self.repo)
        ensure_default_keywords(self.repo)

    def telethon_ready(self) -> bool:
        gw = self.gateway()
        return bool(gw.configured and gw.session_exists)

    # ------------------------------------------------------------ connection
    def local_status(self) -> dict[str, Any]:
        """Status without any network call (safe to render on every UI rerun)."""
        settings = self.settings()
        gw = self._gateway_factory(settings)
        return {
            "configured": bool(settings.telegram_api_id and str(settings.telegram_api_hash or "").strip()),
            "session_exists": bool(gw.session_exists),
            "session_path": str(gw.session_file),
            "api_id_set": bool(settings.telegram_api_id),
            "api_hash_set": bool(str(settings.telegram_api_hash or "").strip()),
            "phone_set": bool(settings.telegram_phone),
            "phone": mask_phone(settings.telegram_phone) if settings.telegram_phone else "",
            "env_path": str(settings.resolved_env_path),
        }

    def connection_status(self) -> dict[str, Any]:
        settings = self.settings()
        gw = self._gateway_factory(settings)
        status = gw.status()
        status["phone"] = mask_phone(settings.telegram_phone) if settings.telegram_phone else ""
        status["api_id_set"] = bool(settings.telegram_api_id)
        status["api_hash_set"] = bool(str(settings.telegram_api_hash or "").strip())
        status["phone_set"] = bool(settings.telegram_phone)
        return status

    def send_code(self, phone: str) -> dict[str, Any]:
        return self._gateway_factory(self.settings()).send_code(phone)

    def sign_in(self, code: str, phone: str | None = None, password: str | None = None) -> dict[str, Any]:
        return self._gateway_factory(self.settings()).sign_in(code, phone=phone, password=password)

    def cancel_login(self, phone: str | None = None) -> None:
        self._gateway_factory(self.settings()).cancel_login(phone)

    def logout(self) -> dict[str, Any]:
        return self._gateway_factory(self.settings()).logout()

    # ---------------------------------------------------------------- sources
    def add_source_from_input(self, value: str, *, title: str = "", kind: str = "unknown") -> TelegramSource:
        link = parse_telegram_link(value)
        if not link.is_valid:
            raise TelegramSourceError(link.error or "Некорректная ссылка или username.")
        if link.kind == "public" and link.username:
            return self.store.add_source(
                kind=kind if kind in {"channel", "group"} else "unknown",
                username=link.username,
                title=title or f"@{link.username}",
                link=telegram_message_url(link.username),
            )
        if link.kind == "private" and link.internal_chat_id:
            return self.store.add_source(
                kind=kind if kind in {"channel", "group"} else "unknown",
                internal_id=link.internal_chat_id,
                title=title or f"Беседа t.me/c/{link.internal_chat_id}",
                link=telegram_message_url(None, None, internal_chat_id=link.internal_chat_id),
            )
        if link.kind == "invite" and link.invite_hash:
            return self.store.add_source(
                kind="unknown",
                invite_hash=link.invite_hash,
                title=title or f"Приглашение +{link.invite_hash[:6]}…",
                link=f"https://t.me/+{link.invite_hash}",
            )
        raise TelegramSourceError("Не удалось определить беседу по ссылке.")

    def add_resolved_source(self, info: dict[str, Any]) -> TelegramSource:
        """Add a chat previously resolved via check_link (only when accessible and suitable)."""
        if not info.get("accessible"):
            raise TelegramSourceError("Беседа недоступна аккаунту — добавить её нельзя.")
        quality = info.get("quality")
        if isinstance(quality, dict) and quality.get("verdict") == "unsuitable":
            raise TelegramSourceError(
                "Источник не прошёл проверку качества (нет доступа/чтения или в выборке нет объявлений с заказами)."
            )
        username = clean_username(info.get("username"))
        chat_id = info.get("chat_id")
        internal_id = info.get("internal_id") or chat_id
        if not username and not internal_id:
            raise TelegramSourceError("Не удалось определить username или ID беседы.")
        return self.store.add_source(
            kind=info.get("kind") if info.get("kind") in {"channel", "group"} else "unknown",
            username=username,
            chat_id=int(chat_id) if chat_id is not None else None,
            internal_id=int(internal_id) if internal_id is not None else None,
            title=str(info.get("title") or (f"@{username}" if username else "")),
            link=str(info.get("link") or telegram_message_url(username, None, internal_chat_id=internal_id)),
        )

    def check_source(self, source_id: int, *, limit: int = 3) -> dict[str, Any]:
        """Check availability and readability of one source; persist result and stats."""
        source = self.store.get_source(source_id)
        if source is None:
            raise TelegramSourceError("Источник не найден.")
        settings = self.settings()
        keywords = list_keywords(self.repo, enabled_only=True)
        gw = self._gateway_factory(settings)
        result: dict[str, Any] = {
            "source_id": source.id, "ok": False, "status": "error", "via": "", "error": None,
            "title": source.title, "kind": source.kind, "username": source.username,
            "messages_checked": 0, "relevant": 0, "relevance_score": None, "sample": [], "note": "",
            "quality": None,
        }

        if gw.configured and gw.session_exists:
            resolved = gw.resolve(source.public_url or source.username or source.link)
            if not resolved.accessible:
                status = "no_access" if (resolved.error and ("не состоит" in resolved.error or "не имеет доступа" in resolved.error)) else "error"
                self.store.record_check(source.id, status=status, error=resolved.error or NO_ACCESS_MESSAGE, success=False, title=resolved.title or None)
                result.update({"status": status, "error": resolved.error or NO_ACCESS_MESSAGE, "via": "telethon"})
                return result
            if not resolved.can_read:
                message = resolved.error or "Чтение сообщений недоступно для этого аккаунта."
                self.store.record_check(source.id, status="no_access", error=message, success=False, title=resolved.title or None)
                result.update({"status": "no_access", "error": message, "via": "telethon"})
                return result
            probe = {
                "username": resolved.username or source.username,
                "chat_id": resolved.chat_id,
                "internal_id": resolved.internal_id,
                "kind": resolved.kind,
                "invite_hash": source.invite_hash,
                "title": resolved.title,
            }
            messages = []
            try:
                messages = gw.fetch_messages(probe, limit=max(1, min(20, limit)), min_id=0, since=None)
            except TelegramFloodWait as exc:
                self.store.record_check(source.id, status="flood_wait", error=str(exc), success=False, title=resolved.title or None)
                result.update({"status": "flood_wait", "error": str(exc), "via": "telethon"})
                return result
            except TelegramError as exc:
                self.store.record_check(source.id, status="error", error=str(exc), success=False, title=resolved.title or None)
                result.update({"status": "error", "error": str(exc), "via": "telethon"})
                return result
            texts = [normalize_text(m.text) for m in messages if len(normalize_text(m.text)) >= MIN_MESSAGE_LENGTH]
            relevant = sum(1 for t in texts if evaluate_telegram_message(t, keywords)[0])
            relevance = round(relevant / len(texts), 3) if texts else None
            quality = evaluate_source_quality(
                texts, keywords, kind=resolved.kind,
                participants_count=resolved.participants_count, accessible=True, readable=True,
            )
            self.store.record_check(
                source.id, status="ok", error=None, success=True, title=resolved.title or None,
                kind=resolved.kind, username=resolved.username, chat_id=resolved.chat_id,
                internal_id=resolved.internal_id, relevance_score=relevance,
                link=telegram_message_url(resolved.username, None, internal_chat_id=resolved.internal_id) or None,
            )
            result.update({
                "ok": True, "status": "ok", "via": "telethon", "title": resolved.title, "kind": resolved.kind,
                "username": resolved.username, "messages_checked": len(texts), "relevant": relevant,
                "relevance_score": relevance, "quality": quality,
                "sample": [{"message_id": m.message_id, "text": truncate(m.text, 500), "date": m.date, "link": m.link} for m in messages[:limit]],
                "note": f"Доступ и чтение подтверждены через официальный Telegram API (Telethon). Качество источника: {quality['score']:.0f}/100 ({quality['verdict_label']}).",
            })
            return result

        # Fallback: public web preview (only public channels with username).
        if not source.username:
            message = "Нужен авторизованный Telethon: публичное веб-превью доступно только для публичных каналов с username."
            self.store.record_check(source.id, status="no_access", error=message, success=False)
            result.update({"status": "no_access", "error": message, "via": "public_preview"})
            return result
        try:
            messages, title = fetch_public_preview_messages(source.username, limit=max(1, min(20, limit)), timeout=min(10.0, float(settings.public_preview_timeout)))
        except Exception as exc:
            message = str(exc)
            if "Сетевая ошибка" in message:
                message += (
                    " Веб-превью t.me недоступно из этой сети. Настройте Telethon (официальный вход) на вкладке «Подключение Telegram»."
                )
            self.store.record_check(source.id, status="error", error=message, success=False)
            result.update({"status": "error", "error": message, "via": "public_preview"})
            return result
        texts = [normalize_text(m.text) for m in messages if len(normalize_text(m.text)) >= MIN_MESSAGE_LENGTH]
        relevant = sum(1 for t in texts if evaluate_telegram_message(t, keywords)[0])
        relevance = round(relevant / len(texts), 3) if texts else None
        quality = evaluate_source_quality(
            texts, keywords, kind="channel", participants_count=None, accessible=True, readable=True,
        )
        self.store.record_check(
            source.id, status="ok", error=None, success=True, title=title, kind="channel", relevance_score=relevance,
        )
        result.update({
            "ok": True, "status": "ok", "via": "public_preview", "title": title, "kind": "channel",
            "messages_checked": len(texts), "relevant": relevant, "relevance_score": relevance,
            "quality": quality,
            "sample": [{"message_id": m.message_id, "text": truncate(m.text, 500), "date": m.date, "link": m.link} for m in messages[:limit]],
            "note": f"Доступно публичное веб-превью канала. Для групп и полной истории нужен Telethon. Качество источника: {quality['score']:.0f}/100 ({quality['verdict_label']}).",
        })
        return result

    def check_all_sources(self, *, limit: int = 3) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for source in self.store.list_sources():
            if not source.enabled:
                continue
            results.append(self.check_source(source.id, limit=limit))
            time_sleep = 0.3 if self.telethon_ready() else 0.5
            try:
                import time

                time.sleep(time_sleep)
            except Exception:
                pass
        return results

    def check_link(self, value: str, *, limit: int = 3) -> dict[str, Any]:
        """Check a t.me link: public post, private /c/ post or invite link. Does not add anything."""
        link = parse_telegram_link(value)
        base: dict[str, Any] = {
            "input": value, "valid": link.is_valid, "kind": link.kind, "accessible": False, "readable": False,
            "error": link.error, "info": {}, "sample": [], "relevance_score": None, "already_added": False,
            "can_add": False, "username": link.username, "message_id": link.message_id, "quality": None,
        }
        if not link.is_valid:
            return base
        settings = self.settings()
        gw = self._gateway_factory(settings)
        if not gw.configured:
            base["error"] = "Не заданы TELEGRAM_API_ID и TELEGRAM_API_HASH — проверка ссылок через официальный API недоступна."
            return base
        if not gw.session_exists:
            base["error"] = "Сессия Telegram не создана — выполните вход по коду на вкладке «Подключение Telegram»."
            return base
        data = gw.check_link(link, limit=limit)
        keywords = list_keywords(self.repo, enabled_only=True)
        texts = [normalize_text(str(s.get("text") or "")) for s in data.get("sample_messages", [])]
        texts = [t for t in texts if len(t) >= MIN_MESSAGE_LENGTH]
        relevant = sum(1 for t in texts if evaluate_telegram_message(t, keywords)[0])
        relevance = round(relevant / len(texts), 3) if texts else None
        if data.get("readable") and data.get("sample_messages"):
            readable_probe: bool | None = True
        elif data.get("readable"):
            readable_probe = True
        else:
            readable_probe = data.get("readable")
        quality = evaluate_source_quality(
            texts, keywords, kind=str(data.get("kind") or "unknown"),
            participants_count=data.get("participants_count"),
            accessible=bool(data.get("accessible")),
            readable=bool(data.get("readable")),
        )
        already = False
        if data.get("username"):
            already = self.store.find_by_username(str(data["username"])) is not None
        elif data.get("chat_id") is not None:
            already = self.store.find_by_chat_id(int(data["chat_id"])) is not None
        can_add = bool(
            data.get("accessible")
            and readable_probe
            and (data.get("username") or data.get("chat_id") or data.get("internal_id"))
            and not already
            and quality.get("verdict") != "unsuitable"
        )
        base.update({
            "accessible": bool(data.get("accessible")),
            "readable": bool(data.get("readable")),
            "error": data.get("error"),
            "info": {
                "accessible": bool(data.get("accessible")),
                "quality": quality,
                **{k: data.get(k) for k in ("title", "kind", "username", "chat_id", "internal_id", "link", "message_id", "message_text", "message_date", "sender_username", "sender_name", "participants_count")},
            },
            "sample": data.get("sample_messages", []),
            "relevance_score": relevance,
            "quality": quality,
            "already_added": already,
            "can_add": can_add,
        })
        return base

    def dialog_candidates(self, *, limit: int = 200) -> list[Candidate]:
        """Candidates from channels/groups the authorized account already has access to.

        Read-only: uses Telethon iter_dialogs, never joins new chats. Requires a
        configured API + existing session; raises TelegramSourceError otherwise.
        """
        gw = self.gateway()
        if not gw.configured:
            raise TelegramSourceError("Не заданы TELEGRAM_API_ID и TELEGRAM_API_HASH — список диалогов недоступен.")
        if not gw.session_exists:
            raise TelegramSourceError("Сессия Telegram не создана — выполните вход по коду на вкладке «Подключение Telegram».")
        if not hasattr(gw, "list_dialogs"):
            raise TelegramSourceError("Шлюз Telegram не поддерживает чтение диалогов.")
        try:
            dialogs = gw.list_dialogs(limit=max(1, min(500, int(limit))))
        except TelegramError as exc:
            raise TelegramSourceError(f"Не удалось получить диалоги: {exc}") from exc
        return candidates_from_dialogs(dialogs)

    def import_sources(self, content: bytes | str, filename: str = "") -> dict[str, Any]:
        """Import TXT or CSV with links/usernames. Adds valid entries (disabled sources are skipped)."""
        text = _decode_upload(content) if isinstance(content, bytes) else str(content)
        name = (filename or "").lower()
        rows: list[list[str]] = []
        if name.endswith(".csv"):
            try:
                rows = [row for row in csv.reader(io.StringIO(text)) if any(cell.strip() for cell in row)]
            except csv.Error as exc:
                return {"added": [], "skipped": [], "errors": [f"Не удалось разобрать CSV: {exc}"]}
        else:
            for line in text.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith(("#", "//")):
                    continue
                # TXT may be "link;name" or "link,name" or just "link".
                if ";" in stripped or "," in stripped:
                    rows.append([c.strip() for c in stripped.replace(";", ",").split(",")])
                else:
                    rows.append([stripped])
        added: list[str] = []
        skipped: list[str] = []
        errors: list[str] = []
        for index, row in enumerate(rows[:MAX_IMPORT_ROWS]):
            cells = [c.strip() for c in row if c.strip()]
            if not cells:
                continue
            lowered = [c.lower() for c in cells]
            if index == 0 and any(c in {"link", "url", "username", "channel", "ссылка", "канал", "username/ссылка", "источник"} for c in lowered):
                continue  # header row
            candidate = next((c for c in cells if ("t.me/" in c or "telegram.me/" in c or c.startswith("@") or parse_telegram_link(c).is_valid)), "")
            if not candidate:
                candidate = cells[0]
            title = ""
            for c in cells:
                if c != candidate and not parse_telegram_link(c).is_valid:
                    title = c[:120]
                    break
            try:
                src = self.add_source_from_input(candidate, title=title)
                added.append(f"{src.display_name} ({src.link or src.username or src.id})")
            except TelegramSourceError as exc:
                msg = str(exc)
                if "уже добавлен" in msg.lower() or "уже добавлена" in msg.lower():
                    skipped.append(f"{candidate}: {msg}")
                else:
                    errors.append(f"{candidate}: {msg}")
        result = {"added": added, "skipped": skipped, "errors": errors, "total_rows": len(rows)}
        try:
            self.repo.add_event(
                "settings",
                f"Импорт Telegram-источников: добавлено {len(added)}, пропущено {len(skipped)}, ошибок {len(errors)}.",
                level="info" if not errors else "warning",
                meta={"added": len(added), "skipped": len(skipped), "errors": len(errors)},
            )
        except Exception:
            pass
        return result

    # -------------------------------------------------------------- history scan
    def history_scan(self, source_id: int, *, days: int | None = None, limit: int | None = None, notify: bool = False) -> dict[str, Any]:
        """Initial/history scan for one source via the regular pipeline (background job recommended)."""
        from ..pipeline import CollectionPipeline
        from ..sources.telegram_source import TelegramAdapter

        source = self.store.get_source(source_id)
        if source is None:
            raise TelegramSourceError("Источник не найден.")
        settings = self.settings()
        settings.telegram_history_days = max(1, min(365, int(days or settings.telegram_history_days)))
        if limit:
            settings.telegram_limit_per_source = max(10, min(1000, int(limit)))
        adapter = TelegramAdapter(settings, settings.source_cfg("telegram"))
        adapter.repo = self.repo
        adapter.only_source_ids = {source_id}
        adapter.force_history = True
        pipeline = CollectionPipeline(settings, self.repo, adapters=[adapter])
        report = pipeline.run(source_keys=[adapter.key], notify=notify)
        return {
            "summary": report.summary_text(),
            "report": report.to_dict(),
            "source": self.store.get_source(source_id).__dict__ if self.store.get_source(source_id) else None,
        }
