"""Telethon gateway (official Telegram API).

All Telegram network access goes through this module:
  * account authorization (send code -> sign in -> optional 2FA password);
  * status check, logout (revokes the session) and local session cleanup;
  * resolving public usernames, private t.me/c/<id>/<msg> links and t.me/+invite links;
  * reading message history / new messages from chats the account already has access to.

Rules:
  * only official API credentials and an authorized user session are used;
  * the app never joins chats, never uses invite links automatically and never
    bypasses privacy/authorization restrictions;
  * FloodWait and other Telegram limits are reported to the caller, never bypassed.

Telethon is imported lazily so the rest of the app works without network/Telethon.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import re
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..config import Settings, write_env_value
from ..utils import ensure_utc, truncate, utcnow
from .links import TelegramLink, parse_telegram_link, telegram_message_url

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class TelegramError(Exception):
    """Base class for user-facing Telegram errors."""


class TelegramNotConfigured(TelegramError):
    pass


class TelegramNotAuthorized(TelegramError):
    pass


class TelegramFloodWait(TelegramError):
    def __init__(self, message: str, wait_seconds: int = 0):
        super().__init__(message)
        self.wait_seconds = int(wait_seconds or 0)


class TelegramAccessError(TelegramError):
    pass


class TelegramNetworkError(TelegramError):
    pass


NO_ACCESS_MESSAGE = "Аккаунт не состоит в этой беседе или не имеет доступа к сообщению."
NOT_AUTHORIZED_MESSAGE = "Сессия Telegram не авторизована. Выполните вход по коду на вкладке «Подключение Telegram»."
NOT_CONFIGURED_MESSAGE = (
    "Не заданы TELEGRAM_API_ID и TELEGRAM_API_HASH. Получите их на https://my.telegram.org → "
    "API development tools и сохраните в форме подключения Telegram."
)


# ---------------------------------------------------------------------------
# Data transfer objects
# ---------------------------------------------------------------------------

@dataclass
class ResolvedChat:
    accessible: bool
    can_read: bool
    title: str = ""
    kind: str = "unknown"  # channel | group | unknown
    username: str | None = None
    chat_id: int | None = None
    internal_id: int | None = None
    link: str = ""
    message_id: int | None = None
    message_text: str | None = None
    message_date: datetime | None = None
    sender_username: str | None = None
    sender_name: str | None = None
    error: str | None = None
    participants_count: int | None = None
    about: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "accessible": self.accessible,
            "can_read": self.can_read,
            "title": self.title,
            "kind": self.kind,
            "username": self.username,
            "chat_id": self.chat_id,
            "internal_id": self.internal_id,
            "link": self.link,
            "message_id": self.message_id,
            "message_text": self.message_text,
            "message_date": self.message_date,
            "sender_username": self.sender_username,
            "sender_name": self.sender_name,
            "error": self.error,
            "participants_count": self.participants_count,
            "about": self.about,
        }


@dataclass
class TelegramMessageData:
    message_id: int
    text: str
    date: datetime | None
    chat_title: str
    chat_username: str | None = None
    chat_kind: str = "unknown"
    chat_id: int | None = None
    internal_id: int | None = None
    sender_id: int | None = None
    sender_name: str | None = None
    sender_username: str | None = None
    sender_url: str | None = None
    link: str = ""
    is_broadcast: bool = False
    views: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Persistent event loop (keeps a pending login client alive between UI reruns)
# ---------------------------------------------------------------------------

class _AsyncRunner:
    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def _ensure(self) -> asyncio.AbstractEventLoop:
        if self._loop is not None and self._thread is not None and self._thread.is_alive():
            return self._loop
        with self._lock:
            if self._loop is not None and self._thread is not None and self._thread.is_alive():
                return self._loop
            loop = asyncio.new_event_loop()
            ready = threading.Event()

            def runner() -> None:
                asyncio.set_event_loop(loop)
                ready.set()
                loop.run_forever()

            thread = threading.Thread(target=runner, name="bidloom-telegram-loop", daemon=True)
            thread.start()
            ready.wait(5.0)
            self._loop, self._thread = loop, thread
            return loop

    def run(self, coro: Any, *, timeout: float = 120.0) -> Any:
        loop = self._ensure()
        future = asyncio.run_coroutine_threadsafe(coro, loop)
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError as exc:
            future.cancel()
            raise TelegramNetworkError(f"Telegram не ответил за {timeout:.0f} с. Проверьте подключение к интернету.") from exc


_RUNNER = _AsyncRunner()
_PENDING: dict[str, dict[str, Any]] = {}
_PENDING_LOCK = threading.Lock()


def _phone_key(phone: str | None) -> str:
    digits = re.sub(r"\D", "", phone or "")
    return "+" + digits if digits else ""


def _clean_phone(phone: str | None) -> str:
    raw = (phone or "").strip().replace(" ", "").replace("-", "").replace("(", "").replace(")", "")
    if raw and not raw.startswith("+"):
        raw = "+" + raw
    return raw


def mask_phone(phone: str | None) -> str:
    digits = re.sub(r"\D", "", phone or "")
    if len(digits) < 5:
        return "—"
    return f"+{digits[0]}***{digits[-2:]}"


def _user_dict(me: Any) -> dict[str, Any]:
    first = str(getattr(me, "first_name", "") or "")
    last = str(getattr(me, "last_name", "") or "")
    username = getattr(me, "username", None)
    return {
        "id": getattr(me, "id", None),
        "username": username,
        "first_name": first,
        "last_name": last,
        "display_name": " ".join(p for p in [first, last] if p).strip() or (f"@{username}" if username else "Telegram"),
        "phone_masked": mask_phone(getattr(me, "phone", None)),
    }


def _kind_of(entity: Any) -> str:
    name = type(entity).__name__
    if name == "Channel":
        return "channel" if bool(getattr(entity, "broadcast", False)) else "group"
    if name == "Chat":
        return "group"
    return "unknown"


def _entity_username(entity: Any) -> str | None:
    value = getattr(entity, "username", None)
    return str(value) if value else None


def _message_link(chat_username: str | None, internal_id: int | None, fallback_id: int | None, message_id: int) -> str:
    if chat_username:
        return telegram_message_url(chat_username, message_id)
    if internal_id is not None:
        return telegram_message_url(None, message_id, internal_chat_id=internal_id)
    if fallback_id is not None:
        return telegram_message_url(None, message_id, internal_chat_id=abs(int(fallback_id)))
    return ""


class TelegramGateway:
    """Thin synchronous facade over Telethon. Tests inject a fake gateway instead."""

    def __init__(self, settings: Settings, *, client_factory: Any | None = None):
        self.settings = settings
        self._client_factory = client_factory

    # ------------------------------------------------------------ properties
    @property
    def configured(self) -> bool:
        return bool(self.settings.telegram_api_id and str(self.settings.telegram_api_hash or "").strip())

    @property
    def session_base(self) -> Path:
        return self.settings.resolved_telegram_session

    @property
    def session_file(self) -> Path:
        return self.settings.resolved_telegram_session.with_suffix(".session")

    @property
    def session_exists(self) -> bool:
        return self.session_file.exists()

    # ---------------------------------------------------------------- client
    def _new_client(self) -> Any:
        if not self.configured:
            raise TelegramNotConfigured(NOT_CONFIGURED_MESSAGE)
        self.settings.ensure_dirs()
        if self._client_factory is not None:
            return self._client_factory(str(self.session_base))
        try:
            from telethon import TelegramClient
        except ImportError as exc:  # pragma: no cover
            raise TelegramError("Библиотека Telethon не установлена.") from exc
        return TelegramClient(
            str(self.session_base),
            int(self.settings.telegram_api_id),
            str(self.settings.telegram_api_hash).strip(),
            flood_sleep_threshold=0,
            connection_retries=2,
            retry_delay=1,
            timeout=15,
            auto_reconnect=False,
            receive_updates=False,
        )

    @staticmethod
    def _map_error(exc: BaseException) -> BaseException:
        """Translate Telethon exceptions into clear Russian user-facing errors."""
        if isinstance(exc, TelegramError):
            return exc
        name = type(exc).__name__
        try:
            from telethon import errors
        except Exception:  # pragma: no cover
            errors = None  # type: ignore[assignment]
        wait = 0
        if errors is not None and isinstance(exc, (errors.FloodWaitError, errors.SlowModeWaitError)):
            wait = int(getattr(exc, "seconds", 0) or 0)
            return TelegramFloodWait(
                f"Telegram ограничил частоту запросов (FloodWait): подождите {wait} с. "
                "Обработка приостановлена, ограничение не обходится.",
                wait_seconds=wait,
            )
        if name in {"SessionPasswordNeededError"}:
            return TelegramError("У аккаунта включена двухфакторная защита: введите облачный пароль.")
        if name in {"PhoneCodeInvalidError"}:
            return TelegramError("Неверный код подтверждения. Проверьте код в Telegram и попробуйте снова.")
        if name in {"PhoneCodeExpiredError"}:
            return TelegramError("Код подтверждения истёк. Запросите новый код.")
        if name in {"PasswordHashInvalidError"}:
            return TelegramError("Неверный облачный пароль (двухфакторная защита).")
        if name in {"PhoneNumberInvalidError"}:
            return TelegramError("Некорректный номер телефона. Укажите номер в международном формате, например +79991234567.")
        if name in {"PhoneNumberBannedError"}:
            return TelegramError("Этот номер заблокирован в Telegram.")
        if name in {"AuthKeyUnregisteredError", "SessionRevokedError", "UserDeactivatedError", "UserDeactivatedBanError", "AuthKeyError"}:
            return TelegramNotAuthorized("Сессия Telegram недействительна или отозвана. Выполните вход заново.")
        if name in {"UsernameNotOccupiedError", "UsernameInvalidError"}:
            return TelegramAccessError("Канал или группа с таким username не найдены.")
        if name in {"ChannelPrivateError", "ChatForbiddenError", "ChannelInvalidError", "PeerIdInvalidError"}:
            return TelegramAccessError(NO_ACCESS_MESSAGE)
        if name in {"InviteHashExpiredError"}:
            return TelegramAccessError("Ссылка-приглашение недействительна или истекла.")
        if name in {"InviteHashInvalidError"}:
            return TelegramAccessError("Некорректная ссылка-приглашение.")
        if isinstance(exc, (ConnectionError, TimeoutError, OSError, asyncio.TimeoutError)) or name in {"ConnectionError", "TimeoutError"}:
            return TelegramNetworkError(
                "Нет соединения с Telegram (сеть недоступна или Telegram заблокирован в этой сети). "
                "Проверьте интернет/прокси; приложение не обходит блокировки."
            )
        if errors is not None and isinstance(exc, errors.RPCError):
            return TelegramError(f"Ошибка Telegram API: {name}: {truncate(str(exc), 160)}")
        if isinstance(exc, ValueError):
            return TelegramAccessError("Чат не найден или недоступен для этого аккаунта.")
        return TelegramError(f"Ошибка Telegram ({name}): {truncate(str(exc), 180)}")

    # --------------------------------------------------------------- helpers
    async def _connect_authorized(self, timeout: float = 30.0) -> Any:
        client = self._new_client()
        try:
            await asyncio.wait_for(client.connect(), timeout=timeout)
        except Exception as exc:
            try:
                await client.disconnect()
            except Exception:
                pass
            raise self._map_error(exc) from exc
        try:
            authorized = await client.is_user_authorized()
        except Exception as exc:
            await self._safe_disconnect(client)
            raise self._map_error(exc) from exc
        if not authorized:
            await self._safe_disconnect(client)
            raise TelegramNotAuthorized(NOT_AUTHORIZED_MESSAGE)
        return client

    @staticmethod
    async def _safe_disconnect(client: Any) -> None:
        try:
            await client.disconnect()
        except Exception:
            pass

    # ---------------------------------------------------------------- status
    def status(self) -> dict[str, Any]:
        """Check credentials/session and (if possible) the live authorization state."""
        base = {
            "configured": self.configured,
            "session_exists": self.session_exists,
            "session_path": str(self.session_file),
            "authorized": False,
            "user": None,
            "error": None,
            "network_error": False,
        }
        if not self.configured:
            base["error"] = NOT_CONFIGURED_MESSAGE
            return base
        if not self.session_exists:
            base["error"] = "Сессия ещё не создана. Введите номер телефона и подтвердите вход по коду."
            return base
        try:
            info = _RUNNER.run(self._status_async(), timeout=40.0)
            base.update(info)
        except TelegramError as exc:
            base["error"] = str(exc)
            base["network_error"] = isinstance(exc, TelegramNetworkError)
            base["authorized"] = self.session_exists and not isinstance(exc, TelegramNotAuthorized)
        except Exception as exc:  # pragma: no cover
            base["error"] = f"Ошибка проверки статуса: {type(exc).__name__}: {truncate(str(exc), 160)}"
        return base

    async def _status_async(self) -> dict[str, Any]:
        client = await self._connect_authorized(timeout=15.0)
        try:
            me = await client.get_me()
            return {"authorized": True, "user": _user_dict(me), "error": None, "network_error": False}
        finally:
            await self._safe_disconnect(client)

    # ----------------------------------------------------------- authorization
    def send_code(self, phone: str) -> dict[str, Any]:
        cleaned = _clean_phone(phone or self.settings.telegram_phone)
        if not re.fullmatch(r"\+\d{7,15}", cleaned):
            raise TelegramError("Укажите телефон в международном формате, например +79991234567.")
        if not self.configured:
            raise TelegramNotConfigured(NOT_CONFIGURED_MESSAGE)
        self.cancel_login(cleaned)
        result = _RUNNER.run(self._send_code_async(cleaned), timeout=45.0)
        try:
            write_env_value("TELEGRAM_PHONE", cleaned)
            self.settings.telegram_phone = cleaned
        except Exception:
            pass
        return result

    async def _send_code_async(self, phone: str) -> dict[str, Any]:
        client = self._new_client()
        try:
            await asyncio.wait_for(client.connect(), timeout=20.0)
            if await client.is_user_authorized():
                me = await client.get_me()
                await self._safe_disconnect(client)
                return {"sent": False, "already_authorized": True, "user": _user_dict(me)}
            sent = await client.send_code_request(phone)
            with _PENDING_LOCK:
                _PENDING[phone] = {"client": client, "phone_code_hash": sent.phone_code_hash, "created_at": utcnow()}
            return {"sent": True, "already_authorized": False, "timeout": getattr(sent, "timeout", None)}
        except Exception as exc:
            await self._safe_disconnect(client)
            raise self._map_error(exc) from exc

    def sign_in(self, code: str, phone: str | None = None, password: str | None = None) -> dict[str, Any]:
        key = _clean_phone(phone or self.settings.telegram_phone)
        value = re.sub(r"\s+", "", code or "")
        if not key or not value:
            raise TelegramError("Введите код подтверждения из Telegram.")
        with _PENDING_LOCK:
            pending = _PENDING.get(key)
        if not pending:
            raise TelegramError("Сначала запросите код подтверждения (шаг 1), затем введите полученный код.")
        return _RUNNER.run(self._sign_in_async(key, pending, value, password), timeout=60.0)

    async def _sign_in_async(self, key: str, pending: dict[str, Any], code: str, password: str | None) -> dict[str, Any]:
        client = pending["client"]
        try:
            try:
                await client.sign_in(phone=key, code=code, phone_code_hash=pending["phone_code_hash"])
            except Exception as exc:
                if type(exc).__name__ == "SessionPasswordNeededError":
                    if not password:
                        return {"authorized": False, "needs_password": True, "message": "У аккаунта включена двухфакторная защита. Введите облачный пароль."}
                    await client.sign_in(password=password)
                else:
                    raise
            me = await client.get_me()
            await self._safe_disconnect(client)
            with _PENDING_LOCK:
                _PENDING.pop(key, None)
            return {"authorized": True, "needs_password": False, "user": _user_dict(me)}
        except Exception as exc:
            mapped = self._map_error(exc)
            if isinstance(mapped, TelegramError) and not isinstance(mapped, (TelegramFloodWait, TelegramNetworkError)):
                # Wrong code/password: keep the pending client so the user can retry.
                raise mapped from exc
            await self._safe_disconnect(client)
            with _PENDING_LOCK:
                _PENDING.pop(key, None)
            raise mapped from exc

    def cancel_login(self, phone: str | None = None) -> None:
        key = _clean_phone(phone) if phone else ""
        with _PENDING_LOCK:
            keys = [key] if key and key in _PENDING else list(_PENDING.keys())
            items = [(_PENDING.pop(k, None)) for k in keys]

        async def _close(clients: list[Any]) -> None:
            for client in clients:
                await self._safe_disconnect(client)

        if any(items):
            try:
                _RUNNER.run(_close([p["client"] for p in items if p and p.get("client")]), timeout=15.0)
            except Exception:
                pass

    def logout(self) -> dict[str, Any]:
        """Log out on the server (revokes the session) and delete local session files."""
        self.cancel_login()
        warning: str | None = None
        if self.configured and self.session_exists:
            try:
                _RUNNER.run(self._logout_async(), timeout=30.0)
            except Exception as exc:
                warning = f"Серверная сессия не подтверждена: {truncate(str(exc), 160)}"
        removed = False
        for suffix in (".session", ".session-journal"):
            path = Path(str(self.session_base) + suffix)
            try:
                if path.exists():
                    path.unlink()
                    removed = True
            except OSError as exc:
                warning = (warning + "; " if warning else "") + f"не удалось удалить {path.name}: {exc}"
        return {"ok": True, "removed": removed, "warning": warning}

    async def _logout_async(self) -> None:
        client = await self._connect_authorized(timeout=15.0)
        try:
            await client.log_out()
        finally:
            await self._safe_disconnect(client)

    # -------------------------------------------------------------- resolving
    def resolve(self, target: str | TelegramLink) -> ResolvedChat:
        """Resolve a public username, message link, private /c/ link or invite link."""
        link = target if isinstance(target, TelegramLink) else parse_telegram_link(target)
        if not link.is_valid:
            return ResolvedChat(
                accessible=False, can_read=False, link=(link.raw or ""),
                error=link.error or "Некорректная ссылка.",
            )
        if not self.configured:
            return ResolvedChat(accessible=False, can_read=False, link=link.canonical_link or link.raw, error=NOT_CONFIGURED_MESSAGE)
        try:
            return _RUNNER.run(self._resolve_async(link), timeout=60.0)
        except TelegramError as exc:
            return ResolvedChat(accessible=False, can_read=False, link=link.canonical_link or link.raw, error=str(exc))
        except Exception as exc:  # pragma: no cover
            return ResolvedChat(accessible=False, can_read=False, link=link.canonical_link or link.raw, error=f"Ошибка проверки ссылки: {type(exc).__name__}: {truncate(str(exc), 140)}")

    @staticmethod
    def _chat_from_entity(entity: Any, link: TelegramLink, *, accessible: bool = True) -> ResolvedChat:
        kind = _kind_of(entity)
        username = _entity_username(entity)
        internal_id = getattr(entity, "id", None)
        title = str(getattr(entity, "title", "") or username or "").strip()
        return ResolvedChat(
            accessible=accessible,
            can_read=accessible and kind in {"channel", "group"},
            title=title,
            kind=kind,
            username=username,
            chat_id=getattr(entity, "id", None),
            internal_id=internal_id,
            link=telegram_message_url(username, link.message_id, internal_chat_id=internal_id) or link.canonical_link or link.raw,
            message_id=link.message_id,
            participants_count=getattr(entity, "participants_count", None),
            about=getattr(entity, "about", None),
        )

    async def _resolve_async(self, link: TelegramLink) -> ResolvedChat:
        client = await self._connect_authorized(timeout=20.0)
        try:
            from telethon.tl.functions.messages import CheckChatInviteRequest
            from telethon.tl.types import Channel, Chat, ChatInviteAlready, PeerChannel, User

            entity: Any = None
            if link.kind == "invite":
                try:
                    invite = await client(CheckChatInviteRequest(link.invite_hash))
                except Exception as exc:
                    mapped = self._map_error(exc)
                    return ResolvedChat(accessible=False, can_read=False, link=link.canonical_link or link.raw, error=str(mapped))
                if isinstance(invite, ChatInviteAlready):
                    entity = invite.chat
                else:
                    title = str(getattr(invite, "title", "") or "")
                    kind = "channel" if getattr(invite, "broadcast", False) else ("group" if getattr(invite, "megagroup", False) else "unknown")
                    return ResolvedChat(
                        accessible=False, can_read=False, title=title, kind=kind,
                        link=link.canonical_link or link.raw,
                        participants_count=getattr(invite, "participants_count", None),
                        about=getattr(invite, "about", None),
                        error=(
                            f"{NO_ACCESS_MESSAGE} Приложение не вступает в беседы автоматически: "
                            "если у вас есть законный доступ, вступите в чат вручную в Telegram и повторите проверку."
                        ),
                    )
            elif link.kind == "private":
                try:
                    entity = await client.get_entity(PeerChannel(int(link.internal_chat_id or 0)))
                except Exception as exc:
                    mapped = self._map_error(exc)
                    if isinstance(mapped, (TelegramFloodWait, TelegramNetworkError)):
                        raise mapped from exc
                    try:
                        from telethon.tl.types import PeerChat

                        entity = await client.get_entity(PeerChat(int(link.internal_chat_id or 0)))
                    except Exception:
                        return ResolvedChat(accessible=False, can_read=False, link=link.canonical_link or link.raw, error=NO_ACCESS_MESSAGE)
            else:
                try:
                    entity = await client.get_entity(link.username)
                except Exception as exc:
                    mapped = self._map_error(exc)
                    if isinstance(mapped, (TelegramFloodWait, TelegramNetworkError)):
                        raise mapped from exc
                    return ResolvedChat(accessible=False, can_read=False, link=link.canonical_link or link.raw, error=f"Канал или группа @{link.username} не найдены или недоступны: {mapped}")

            if isinstance(entity, User):
                return ResolvedChat(accessible=False, can_read=False, link=link.canonical_link or link.raw, error="Ссылка ведёт на личный аккаунт пользователя, а не на канал или группу.")
            if not isinstance(entity, (Channel, Chat)):
                return ResolvedChat(accessible=False, can_read=False, link=link.canonical_link or link.raw, error="Не удалось определить беседу по ссылке.")

            resolved = self._chat_from_entity(entity, link, accessible=True)
            if link.message_id:
                try:
                    msg = await client.get_messages(entity, ids=link.message_id)
                except Exception as exc:
                    mapped = self._map_error(exc)
                    if isinstance(mapped, (TelegramFloodWait, TelegramNetworkError)):
                        raise mapped from exc
                    resolved.error = f"Сообщение не найдено или недоступно: {mapped}"
                    return resolved
                messages = msg if isinstance(msg, list) else [msg]
                message = next((m for m in messages if m is not None), None)
                if message is None:
                    resolved.error = "Сообщение не найдено или недоступно (возможно, удалено)."
                    return resolved
                resolved.message_text = str(getattr(message, "message", "") or "")
                resolved.message_date = ensure_utc(getattr(message, "date", None))
                if resolved.kind == "group":
                    sender = await self._safe_sender(message)
                    if sender is not None and isinstance(sender, User):
                        resolved.sender_username = getattr(sender, "username", None)
                        resolved.sender_name = " ".join(
                            p for p in [getattr(sender, "first_name", ""), getattr(sender, "last_name", "")] if p
                        ).strip() or resolved.sender_username
                resolved.link = telegram_message_url(resolved.username, link.message_id, internal_chat_id=resolved.internal_id) or resolved.link
            return resolved
        finally:
            await self._safe_disconnect(client)

    @staticmethod
    async def _safe_sender(message: Any) -> Any:
        try:
            sender = await message.get_sender()
            return sender
        except Exception:
            return None

    # --------------------------------------------------------------- reading
    def fetch_messages(
        self,
        source: Any,
        *,
        limit: int = 100,
        min_id: int = 0,
        since: datetime | None = None,
    ) -> list[TelegramMessageData]:
        """Read messages from a chat the authorized account has access to.

        source: TelegramSource (or any object/dict with username/chat_id/internal_id/kind/invite_hash).
        min_id: only messages with id > min_id (new messages since the last scan).
        since: only messages newer than this date (initial history window).
        """
        if not self.configured:
            raise TelegramNotConfigured(NOT_CONFIGURED_MESSAGE)
        limit = max(1, min(1000, int(limit)))
        return _RUNNER.run(self._fetch_messages_async(source, limit=limit, min_id=min_id, since=since), timeout=180.0)

    @staticmethod
    def _src_get(source: Any, key: str, default: Any = None) -> Any:
        if isinstance(source, dict):
            return source.get(key, default)
        return getattr(source, key, default)

    async def _entity_for_source(self, client: Any, source: Any) -> Any:
        from telethon.tl.functions.messages import CheckChatInviteRequest
        from telethon.tl.types import ChatInviteAlready, PeerChannel, PeerChat

        username = self._src_get(source, "username")
        invite_hash = self._src_get(source, "invite_hash")
        chat_id = self._src_get(source, "chat_id")
        internal_id = self._src_get(source, "internal_id")
        kind = self._src_get(source, "kind", "unknown")
        if username:
            return await client.get_entity(username)
        if invite_hash:
            invite = await client(CheckChatInviteRequest(invite_hash))
            if isinstance(invite, ChatInviteAlready):
                return invite.chat
            raise TelegramAccessError(f"{NO_ACCESS_MESSAGE} Приложение не вступает в беседы автоматически.")
        ident = chat_id or internal_id
        if ident is None:
            raise TelegramAccessError("У источника не указан username, chat_id или ссылка.")
        ident = int(ident)
        if kind == "group":
            try:
                return await client.get_entity(PeerChannel(ident))
            except Exception:
                return await client.get_entity(PeerChat(ident))
        return await client.get_entity(PeerChannel(ident))

    async def _fetch_messages_async(self, source: Any, *, limit: int, min_id: int, since: datetime | None) -> list[TelegramMessageData]:
        client = await self._connect_authorized(timeout=20.0)
        try:
            from telethon.tl.types import Channel, Chat, User

            try:
                entity = await self._entity_for_source(client, source)
            except Exception as exc:
                raise self._map_error(exc) from exc
            if isinstance(entity, User) or not isinstance(entity, (Channel, Chat)):
                raise TelegramAccessError("Источник не является каналом или группой.")
            chat_title = str(getattr(entity, "title", "") or self._src_get(source, "title", "") or self._src_get(source, "username", "") or "").strip()
            chat_username = _entity_username(entity)
            chat_kind = _kind_of(entity)
            internal_id = getattr(entity, "id", None)
            chat_id = getattr(entity, "id", None)
            is_broadcast = bool(getattr(entity, "broadcast", False))

            collected: list[Any] = []
            try:
                async for message in client.iter_messages(
                    entity, limit=limit, min_id=int(min_id or 0), offset_date=since, wait_time=0
                ):
                    collected.append(message)
            except Exception as exc:
                mapped = self._map_error(exc)
                raise mapped from exc

            sender_cache: dict[int, Any] = {}
            result: list[TelegramMessageData] = []
            for message in collected:
                message_id = int(getattr(message, "id", 0) or 0)
                if message_id <= 0:
                    continue
                text = str(getattr(message, "message", "") or "")
                date = ensure_utc(getattr(message, "date", None))
                sender_id = getattr(message, "sender_id", None)
                sender_name: str | None = chat_title
                sender_username: str | None = None
                sender_url: str | None = None
                if not is_broadcast:
                    sender = None
                    if sender_id is not None:
                        if sender_id in sender_cache:
                            sender = sender_cache[sender_id]
                        else:
                            sender = await self._safe_sender(message)
                            sender_cache[sender_id] = sender
                    if isinstance(sender, User):
                        full = " ".join(p for p in [getattr(sender, "first_name", "") or "", getattr(sender, "last_name", "") or ""] if p).strip()
                        sender_name = full or getattr(sender, "username", None) or chat_title
                        if getattr(sender, "username", None):
                            sender_username = str(sender.username)
                            sender_url = f"https://t.me/{sender.username}"
                    elif isinstance(sender, Channel):
                        # Anonymous admin / linked channel post: no personal username.
                        sender_name = str(getattr(sender, "title", "") or chat_title)
                        sender_username = None
                        sender_url = None
                    else:
                        sender_name = chat_title
                encrypted_link = _message_link(chat_username, internal_id, chat_id, message_id)
                result.append(
                    TelegramMessageData(
                        message_id=message_id,
                        text=text,
                        date=date,
                        chat_title=chat_title,
                        chat_username=chat_username,
                        chat_kind=chat_kind,
                        chat_id=chat_id,
                        internal_id=internal_id,
                        sender_id=sender_id,
                        sender_name=sender_name,
                        sender_username=sender_username,
                        sender_url=sender_url,
                        link=encrypted_link,
                        is_broadcast=is_broadcast,
                        views=getattr(message, "views", None),
                    )
                )
            return result
        finally:
            await self._safe_disconnect(client)

    # ------------------------------------------------------- discovery / comments
    def list_dialogs(self, *, limit: int = 200) -> list[dict[str, Any]]:
        """List channels/groups the authorized account already has in its dialog list.

        Read-only: never joins chats, never resolves invites. Only conversations
        the account lawfully participates in (or public channels it follows) appear.
        """
        if not self.configured:
            raise TelegramNotConfigured(NOT_CONFIGURED_MESSAGE)
        if not self.session_exists:
            raise TelegramNotAuthorized("Сессия Telegram не создана — выполните вход по коду.")
        limit = max(1, min(500, int(limit)))
        return _RUNNER.run(self._list_dialogs_async(limit=limit), timeout=150.0)

    async def _list_dialogs_async(self, *, limit: int) -> list[dict[str, Any]]:
        client = await self._connect_authorized(timeout=20.0)
        try:
            from telethon.tl.types import Channel, Chat, User

            out: list[dict[str, Any]] = []
            try:
                async for dialog in client.iter_dialogs(limit=limit):
                    entity = getattr(dialog, "entity", None)
                    if isinstance(entity, User) or not isinstance(entity, (Channel, Chat)):
                        continue
                    kind = _kind_of(entity)
                    if kind not in {"channel", "group"}:
                        continue
                    username = _entity_username(entity)
                    internal_id = getattr(entity, "id", None)
                    out.append({
                        "title": str(getattr(entity, "title", "") or "").strip(),
                        "kind": kind,
                        "username": username,
                        "chat_id": internal_id,
                        "internal_id": internal_id,
                        "participants_count": getattr(entity, "participants_count", None),
                        "link": telegram_message_url(username, None, internal_chat_id=internal_id),
                        "is_public": bool(username),
                    })
                    if len(out) >= limit:
                        break
            except Exception as exc:
                raise self._map_error(exc) from exc
            return out
        finally:
            await self._safe_disconnect(client)

    def fetch_author_comments(
        self,
        source: Any,
        message_id: int,
        *,
        author_id: int | None = None,
        limit: int = 20,
    ) -> list[str]:
        """Read comments under a group post and keep only the post author's own texts.

        Comments written by other users are ignored, so their contacts are never
        attributed to the author. Broadcast channels usually have no comments.
        """
        if not self.configured:
            return []
        if not self.session_exists or message_id <= 0:
            return []
        return _RUNNER.run(
            self._fetch_author_comments_async(source, message_id=message_id, author_id=author_id, limit=limit),
            timeout=90.0,
        )

    async def _fetch_author_comments_async(
        self, source: Any, *, message_id: int, author_id: int | None, limit: int
    ) -> list[str]:
        client = await self._connect_authorized(timeout=20.0)
        try:
            entity = await self._entity_for_source(client, source)
            texts: list[str] = []
            try:
                async for comment in client.iter_messages(
                    entity, reply_to=int(message_id), limit=max(1, min(100, int(limit)))
                ):
                    if author_id is not None and getattr(comment, "sender_id", None) != author_id:
                        continue
                    value = str(getattr(comment, "message", "") or "").strip()
                    if value:
                        texts.append(value)
            except Exception as exc:
                mapped = self._map_error(exc)
                if isinstance(mapped, (TelegramFloodWait, TelegramAccessError, TelegramNotConfigured, TelegramNotAuthorized)):
                    raise mapped from exc
                return texts
            return texts
        except TelegramError:
            raise
        except Exception as exc:
            raise self._map_error(exc) from exc
        finally:
            await self._safe_disconnect(client)

    # ----------------------------------------------------------------- check
    def check_link(self, target: str | TelegramLink, *, limit: int = 3) -> dict[str, Any]:
        """Resolve a link and, if accessible, read a few recent messages to prove readability."""
        resolved = self.resolve(target)
        data = resolved.to_dict()
        data.update({"readable": False, "sample_messages": [], "last_message_date": None})
        if not resolved.accessible:
            return data
        link = target if isinstance(target, TelegramLink) else parse_telegram_link(target)
        source = {
            "username": resolved.username,
            "chat_id": resolved.chat_id,
            "internal_id": resolved.internal_id,
            "kind": resolved.kind,
            "invite_hash": link.invite_hash if link.kind == "invite" else None,
        }
        try:
            messages = self.fetch_messages(source, limit=max(1, min(20, limit)), min_id=0, since=None)
            data["readable"] = True
            data["sample_messages"] = [
                {"message_id": m.message_id, "text": truncate(m.text, 600), "date": m.date, "link": m.link}
                for m in messages[:limit]
            ]
            if messages:
                data["last_message_date"] = max((m.date for m in messages if m.date), default=None)
            data["title"] = resolved.title or (messages[0].chat_title if messages else resolved.title)
            data["username"] = resolved.username or (messages[0].chat_username if messages else None)
            data["kind"] = resolved.kind if resolved.kind != "unknown" and messages == [] else (messages[0].chat_kind if messages else resolved.kind)
        except TelegramFloodWait as exc:
            data["error"] = str(exc)
        except TelegramError as exc:
            data["error"] = str(exc)
        return data
