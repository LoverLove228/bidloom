"""Parsing and building Telegram links (public, private /c/, invite /+).

Supported inputs:
  * https://t.me/channel_name/123        -> public username + message id
  * https://t.me/c/3134541288/15925      -> private/internal chat id + message id
  * https://t.me/+invite_link            -> invite hash (read-only check, never auto-joined)
  * @username, t.me/username, username   -> public username
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

LinkKind = Literal["public", "private", "invite", "invalid"]

USERNAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{4,31}$")
_INVITE_HASH_RE = re.compile(r"^[A-Za-z0-9_-]{10,64}$")
_RESERVED = {
    "joinchat", "share", "proxy", "socks", "addstickers", "addlist", "addemoji", "addtheme",
    "setlanguage", "confirmphone", "login", "invoice", "boost", "contact", "iv", "bg", "c",
    "s", "channel", "botfather", "spambot", "username", "user", "giftcode", "m", "a", "z",
    "dl", "add", "socks5", "telegram", "durov", "premium", "wallet", "service",
}


@dataclass(frozen=True)
class TelegramLink:
    kind: LinkKind
    raw: str
    username: str | None = None
    message_id: int | None = None
    internal_chat_id: int | None = None
    invite_hash: str | None = None
    error: str | None = None

    @property
    def is_valid(self) -> bool:
        return self.kind != "invalid"

    @property
    def canonical_link(self) -> str:
        if self.kind == "public" and self.username:
            return telegram_message_url(self.username, self.message_id)
        if self.kind == "private" and self.internal_chat_id:
            return telegram_message_url(None, self.message_id, internal_chat_id=self.internal_chat_id)
        if self.kind == "invite" and self.invite_hash:
            return f"https://t.me/+{self.invite_hash}"
        return ""


def is_valid_username(value: str | None) -> bool:
    name = (value or "").strip().lstrip("@")
    return bool(USERNAME_RE.fullmatch(name)) and name.lower() not in _RESERVED


def clean_username(value: str | None) -> str | None:
    name = (value or "").strip().lstrip("@").strip("/")
    return name if is_valid_username(name) else None


def telegram_message_url(
    username: str | None,
    message_id: int | None = None,
    *,
    internal_chat_id: int | None = None,
) -> str:
    """Build https://t.me/<username>/<id> or https://t.me/c/<internal_id>/<id>."""
    if username:
        base = f"https://t.me/{username}"
    elif internal_chat_id is not None:
        base = f"https://t.me/c/{abs(int(internal_chat_id))}"
    else:
        return ""
    if message_id is not None:
        return f"{base}/{int(message_id)}"
    return base


def parse_telegram_link(value: str) -> TelegramLink:
    """Classify a Telegram link / username without making any network calls."""
    raw = (value or "").strip().strip("<>\"'")
    if not raw:
        return TelegramLink(kind="invalid", raw=raw, error="Пустая ссылка или username.")

    # Bare @username or username.
    if " " not in raw and "/" not in raw and "t.me" not in raw.lower() and "telegram.me" not in raw.lower():
        name = raw.lstrip("@").strip()
        if name.lower() == "joinchat":
            return TelegramLink(kind="invalid", raw=raw, error="Укажите полную invite-ссылку t.me/+… или t.me/joinchat/…")
        if is_valid_username(name):
            return TelegramLink(kind="public", raw=raw, username=name)
        return TelegramLink(
            kind="invalid", raw=raw,
            error="Некорректный username: нужно 5–32 символа (латиница, цифры, _), начинается с буквы.",
        )

    text = raw
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", text):
        text = "https://" + text.lstrip("/")
    try:
        parts = urlsplit(text)
    except ValueError:
        return TelegramLink(kind="invalid", raw=raw, error="Некорректная ссылка.")
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if host not in {"t.me", "telegram.me", "telegram.dog"}:
        return TelegramLink(kind="invalid", raw=raw, error="Поддерживаются только ссылки t.me / telegram.me.")

    segments = [seg for seg in parts.path.split("/") if seg]
    if not segments:
        return TelegramLink(kind="invalid", raw=raw, error="В ссылке нет имени канала, группы или сообщения.")

    first = segments[0]
    # Invite links: t.me/+hash or t.me/joinchat/hash
    if first.startswith("+"):
        invite_hash = first[1:]
        if _INVITE_HASH_RE.fullmatch(invite_hash):
            return TelegramLink(kind="invite", raw=raw, invite_hash=invite_hash)
        return TelegramLink(kind="invalid", raw=raw, error="Некорректная invite-ссылка.")
    if first.lower() == "joinchat":
        invite_hash = segments[1] if len(segments) > 1 else ""
        if _INVITE_HASH_RE.fullmatch(invite_hash):
            return TelegramLink(kind="invite", raw=raw, invite_hash=invite_hash)
        return TelegramLink(kind="invalid", raw=raw, error="Некорректная invite-ссылка.")

    # Public preview: t.me/s/<username>[/<id>]
    if first.lower() == "s" and len(segments) >= 2:
        username = segments[1]
        message_id = _parse_int(segments[2]) if len(segments) > 2 else None
        if is_valid_username(username):
            return TelegramLink(kind="public", raw=raw, username=username, message_id=message_id)
        return TelegramLink(kind="invalid", raw=raw, error="Некорректный username в ссылке.")

    # Private/internal link: t.me/c/<internal_chat_id>/<message_id>
    if first.lower() == "c":
        if len(segments) < 2 or not segments[1].isdigit():
            return TelegramLink(kind="invalid", raw=raw, error="Некорректная ссылка t.me/c/…: нет числового ID беседы.")
        internal_chat_id = int(segments[1])
        message_id = _parse_int(segments[2]) if len(segments) > 2 else None
        return TelegramLink(kind="private", raw=raw, internal_chat_id=internal_chat_id, message_id=message_id)

    # Public username, optionally with a message id.
    username = first
    message_id = _parse_int(segments[1]) if len(segments) > 1 else None
    if is_valid_username(username):
        return TelegramLink(kind="public", raw=raw, username=username, message_id=message_id)
    return TelegramLink(
        kind="invalid", raw=raw,
        error="Не удалось распознать ссылку. Примеры: https://t.me/channel_name/123, https://t.me/c/3134541288/15925, https://t.me/+invite_link",
    )


def _parse_int(value: str) -> int | None:
    try:
        number = int(value)
        return number if number > 0 else None
    except (TypeError, ValueError):
        return None


def source_handle(username: str | None, *, internal_chat_id: int | None = None, chat_id: int | None = None, source_id: int | None = None) -> str:
    """Stable handle used in RawPost.external_id and t.me links."""
    if username:
        return username
    if internal_chat_id is not None:
        return f"c{abs(int(internal_chat_id))}"
    if chat_id is not None:
        raw = abs(int(chat_id))
        if str(raw).startswith("100"):
            raw = int(str(raw)[3:]) or raw
        return f"c{raw}"
    return f"src{source_id or 0}"
