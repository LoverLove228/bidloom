"""SQLite-backed Telegram sources, message ledger and editable keyword dictionary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..config import Settings
from ..db import Database
from ..utils import from_iso, to_iso, utcnow
from .keywords import (
    DEFAULT_HASHTAGS,
    DEFAULT_PHRASES,
    KeywordError,
    detect_kind,
    normalize_hashtag,
    normalize_phrase,
)
from .links import clean_username, telegram_message_url

KEYWORDS_SEEDED = "telegram_keywords_seeded_v1"


class TelegramSourceError(ValueError):
    pass


@dataclass
class TelegramSource:
    id: int
    kind: str = "unknown"
    username: str | None = None
    invite_hash: str | None = None
    chat_id: int | None = None
    internal_id: int | None = None
    title: str = ""
    link: str = ""
    enabled: bool = True
    source_status: str = "new"
    last_check_at: Any = None
    last_success_at: Any = None
    last_error: str | None = None
    processed_messages: int = 0
    matched_messages: int = 0
    last_message_id: int = 0
    relevance_score: float | None = None
    added_at: Any = None
    updated_at: Any = None

    @property
    def display_name(self) -> str:
        if self.title:
            return self.title
        if self.username:
            return f"@{self.username}"
        if self.link:
            return self.link
        return f"Источник #{self.id}"

    @property
    def handle(self) -> str:
        if self.username:
            return self.username
        if self.internal_id is not None:
            return f"c{abs(int(self.internal_id))}"
        if self.chat_id is not None:
            raw = abs(int(self.chat_id))
            if str(raw).startswith("100"):
                trimmed = int(str(raw)[3:])
                if trimmed:
                    raw = trimmed
            return f"c{raw}"
        return f"src{self.id}"

    @property
    def kind_label(self) -> str:
        return {"channel": "Канал", "group": "Группа / чат"}.get(self.kind, "Не определён")

    @property
    def public_url(self) -> str:
        return telegram_message_url(self.username, None, internal_chat_id=self.internal_id) or self.link


_SOURCE_FIELDS = {
    "kind", "username", "invite_hash", "chat_id", "internal_id", "title", "link", "enabled",
    "source_status", "last_check_at", "last_success_at", "last_error", "processed_messages",
    "matched_messages", "last_message_id", "relevance_score",
}


def _row_to_source(row: Any) -> TelegramSource:
    return TelegramSource(
        id=int(row["id"]),
        kind=row["kind"] or "unknown",
        username=row["username"],
        invite_hash=row["invite_hash"],
        chat_id=row["chat_id"],
        internal_id=row["internal_id"],
        title=row["title"] or "",
        link=row["link"] or "",
        enabled=bool(row["enabled"]),
        source_status=row["source_status"] or "new",
        last_check_at=from_iso(row["last_check_at"]),
        last_success_at=from_iso(row["last_success_at"]),
        last_error=row["last_error"],
        processed_messages=int(row["processed_messages"] or 0),
        matched_messages=int(row["matched_messages"] or 0),
        last_message_id=int(row["last_message_id"] or 0),
        relevance_score=row["relevance_score"],
        added_at=from_iso(row["added_at"]),
        updated_at=from_iso(row["updated_at"]),
    )


class TelegramSourceStore:
    def __init__(self, repo: Database):
        self.repo = repo

    # ------------------------------------------------------------- reading
    def list_sources(self, *, enabled_only: bool = False) -> list[TelegramSource]:
        sql = "SELECT * FROM telegram_sources"
        if enabled_only:
            sql += " WHERE enabled = 1"
        sql += " ORDER BY enabled DESC, id ASC"
        with self.repo.connect() as conn:
            return [_row_to_source(r) for r in conn.execute(sql).fetchall()]

    def get_source(self, source_id: int) -> TelegramSource | None:
        with self.repo.connect() as conn:
            row = conn.execute("SELECT * FROM telegram_sources WHERE id = ?", (int(source_id),)).fetchone()
            return _row_to_source(row) if row else None

    def find_by_username(self, username: str) -> TelegramSource | None:
        name = (username or "").lstrip("@").strip()
        if not name:
            return None
        with self.repo.connect() as conn:
            row = conn.execute(
                "SELECT * FROM telegram_sources WHERE lower(username) = lower(?) LIMIT 1", (name,)
            ).fetchone()
            return _row_to_source(row) if row else None

    def find_by_chat_id(self, chat_id: int) -> TelegramSource | None:
        with self.repo.connect() as conn:
            row = conn.execute(
                "SELECT * FROM telegram_sources WHERE chat_id = ? OR internal_id = ? LIMIT 1",
                (int(chat_id), abs(int(chat_id))),
            ).fetchone()
            return _row_to_source(row) if row else None

    def count(self) -> int:
        with self.repo.connect() as conn:
            return int(conn.execute("SELECT COUNT(*) AS c FROM telegram_sources").fetchone()["c"])

    # -------------------------------------------------------------- writing
    def add_source(
        self,
        *,
        kind: str = "unknown",
        username: str | None = None,
        invite_hash: str | None = None,
        chat_id: int | None = None,
        internal_id: int | None = None,
        title: str = "",
        link: str = "",
        enabled: bool = True,
    ) -> TelegramSource:
        name = clean_username(username) if username else None
        if username and not name:
            raise TelegramSourceError("Некорректный публичный username (5–32 символа: латиница, цифры, _).")
        if not any([name, invite_hash, chat_id, internal_id]):
            raise TelegramSourceError("Нужно указать username канала/группы, ссылку на сообщение или invite-ссылку.")
        if kind not in {"channel", "group", "unknown"}:
            kind = "unknown"
        link = (link or "").strip()
        if not link:
            if name:
                link = telegram_message_url(name)
            elif internal_id is not None:
                link = telegram_message_url(None, None, internal_chat_id=internal_id)
            elif invite_hash:
                link = f"https://t.me/+{invite_hash}"

        with self.repo.transaction() as conn:
            existing = None
            if name:
                existing = conn.execute("SELECT * FROM telegram_sources WHERE lower(username) = lower(?)", (name,)).fetchone()
            if existing is None and chat_id is not None:
                existing = conn.execute("SELECT * FROM telegram_sources WHERE chat_id = ?", (int(chat_id),)).fetchone()
            if existing is None and internal_id is not None:
                existing = conn.execute("SELECT * FROM telegram_sources WHERE internal_id = ?", (int(internal_id),)).fetchone()
            if existing is None and invite_hash:
                existing = conn.execute("SELECT * FROM telegram_sources WHERE invite_hash = ?", (invite_hash,)).fetchone()
            if existing is not None:
                src = _row_to_source(existing)
                raise TelegramSourceError(f"Источник уже добавлен: {src.display_name} (#{src.id}).")
            now = to_iso(utcnow())
            cur = conn.execute(
                """INSERT INTO telegram_sources
                   (kind, username, invite_hash, chat_id, internal_id, title, link, enabled, source_status, added_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'new', ?, ?)""",
                (
                    kind, name, invite_hash, int(chat_id) if chat_id is not None else None,
                    abs(int(internal_id)) if internal_id is not None else None,
                    (title or "").strip()[:200], link[:500], 1 if enabled else 0, now, now,
                ),
            )
            row = conn.execute("SELECT * FROM telegram_sources WHERE id = ?", (int(cur.lastrowid),)).fetchone()
            return _row_to_source(row)

    def update_source(self, source_id: int, **fields: Any) -> TelegramSource | None:
        updates = {k: v for k, v in fields.items() if k in _SOURCE_FIELDS}
        if not updates:
            return self.get_source(source_id)
        if "enabled" in updates:
            updates["enabled"] = 1 if updates["enabled"] else 0
        if "username" in updates:
            name = clean_username(updates["username"]) if updates["username"] else None
            updates["username"] = name
        if "internal_id" in updates and updates["internal_id"] is not None:
            updates["internal_id"] = abs(int(updates["internal_id"]))
        updates["updated_at"] = to_iso(utcnow())
        assignments = ", ".join(f"{k} = ?" for k in updates)
        with self.repo.transaction() as conn:
            conn.execute(f"UPDATE telegram_sources SET {assignments} WHERE id = ?", (*updates.values(), int(source_id)))
        return self.get_source(source_id)

    def remove_source(self, source_id: int) -> bool:
        with self.repo.transaction() as conn:
            conn.execute("DELETE FROM telegram_messages WHERE source_id = ?", (int(source_id),))
            cur = conn.execute("DELETE FROM telegram_sources WHERE id = ?", (int(source_id),))
            return cur.rowcount > 0

    def set_enabled(self, source_id: int, enabled: bool) -> TelegramSource | None:
        return self.update_source(source_id, enabled=bool(enabled))

    def record_check(
        self,
        source_id: int,
        *,
        status: str,
        error: str | None = None,
        success: bool = False,
        title: str | None = None,
        kind: str | None = None,
        username: str | None = None,
        chat_id: int | None = None,
        internal_id: int | None = None,
        relevance_score: float | None = None,
        link: str | None = None,
    ) -> TelegramSource | None:
        now = to_iso(utcnow())
        fields: dict[str, Any] = {
            "source_status": status,
            "last_check_at": now,
            "last_error": (error or None) and str(error)[:1000],
        }
        if success:
            fields["last_success_at"] = now
        if title:
            fields["title"] = title[:200]
        if kind in {"channel", "group"}:
            fields["kind"] = kind
        if username and clean_username(username):
            # Do not overwrite a username silently if another source already uses it.
            existing = self.find_by_username(username)
            if existing is None or existing.id == int(source_id):
                fields["username"] = clean_username(username)
        if chat_id is not None:
            fields["chat_id"] = int(chat_id)
        if internal_id is not None:
            fields["internal_id"] = abs(int(internal_id))
        if relevance_score is not None:
            fields["relevance_score"] = round(float(relevance_score), 3)
        if link:
            fields["link"] = link[:500]
        return self.update_source(source_id, **fields)

    def record_scan(
        self,
        source_id: int,
        *,
        processed_delta: int = 0,
        matched_delta: int = 0,
        last_message_id: int | None = None,
        status: str | None = None,
        error: str | None = None,
        title: str | None = None,
        kind: str | None = None,
    ) -> TelegramSource | None:
        now = to_iso(utcnow())
        with self.repo.transaction() as conn:
            row = conn.execute("SELECT * FROM telegram_sources WHERE id = ?", (int(source_id),)).fetchone()
            if row is None:
                return None
            new_last = max(int(row["last_message_id"] or 0), int(last_message_id or 0))
            new_status = status or row["source_status"]
            if error is not None:
                new_error = error
            elif new_status == "ok":
                new_error = None
            else:
                new_error = row["last_error"]
            new_title = title or row["title"]
            new_kind = kind if kind in {"channel", "group"} else row["kind"]
            updated = {
                "processed_messages": int(row["processed_messages"] or 0) + max(0, int(processed_delta)),
                "matched_messages": int(row["matched_messages"] or 0) + max(0, int(matched_delta)),
                "last_message_id": new_last,
                "source_status": new_status,
                "last_error": (new_error or None) and str(new_error)[:1000],
                "last_check_at": now,
                "title": new_title,
                "kind": new_kind,
                "updated_at": now,
            }
            if new_status == "ok":
                updated["last_success_at"] = now
            assignments = ", ".join(f"{k} = ?" for k in updated)
            conn.execute(f"UPDATE telegram_sources SET {assignments} WHERE id = ?", (*updated.values(), int(source_id)))
        return self.get_source(source_id)

    # ------------------------------------------------------- message ledger
    def is_processed(self, source_id: int, message_id: int) -> bool:
        with self.repo.connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM telegram_messages WHERE source_id = ? AND message_id = ?",
                (int(source_id), int(message_id)),
            ).fetchone()
            return row is not None

    def processed_ids(self, source_id: int, message_ids: list[int]) -> set[int]:
        ids = [int(m) for m in message_ids]
        if not ids:
            return set()
        placeholders = ",".join("?" for _ in ids)
        with self.repo.connect() as conn:
            rows = conn.execute(
                f"SELECT message_id FROM telegram_messages WHERE source_id = ? AND message_id IN ({placeholders})",
                [int(source_id), *ids],
            ).fetchall()
            return {int(r["message_id"]) for r in rows}

    def mark_message(self, source_id: int, message_id: int, *, matched: bool, lead_id: int | None = None) -> bool:
        """Record a processed message. Returns True when the message was not in the ledger yet."""
        now = to_iso(utcnow())
        with self.repo.transaction() as conn:
            existing = conn.execute(
                "SELECT 1 FROM telegram_messages WHERE source_id = ? AND message_id = ?",
                (int(source_id), int(message_id)),
            ).fetchone()
            conn.execute(
                """INSERT INTO telegram_messages (source_id, message_id, matched, lead_id, processed_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(source_id, message_id) DO UPDATE SET
                       matched = MAX(telegram_messages.matched, excluded.matched),
                       lead_id = COALESCE(excluded.lead_id, telegram_messages.lead_id),
                       processed_at = excluded.processed_at""",
                (int(source_id), int(message_id), 1 if matched else 0, lead_id, now),
            )
            return existing is None

    def link_message_to_lead(self, source_id: int, message_id: int, lead_id: int) -> None:
        with self.repo.transaction() as conn:
            conn.execute(
                "UPDATE telegram_messages SET lead_id = ?, matched = 1 WHERE source_id = ? AND message_id = ?",
                (int(lead_id), int(source_id), int(message_id)),
            )

    def reset_progress(self, source_id: int) -> None:
        """Forget processed messages / last id for a source so history can be rescanned."""
        with self.repo.transaction() as conn:
            conn.execute("DELETE FROM telegram_messages WHERE source_id = ?", (int(source_id),))
            conn.execute(
                "UPDATE telegram_sources SET last_message_id = 0, processed_messages = 0, matched_messages = 0, updated_at = ? WHERE id = ?",
                (to_iso(utcnow()), int(source_id)),
            )

    def stats(self) -> dict[str, Any]:
        with self.repo.connect() as conn:
            row = conn.execute(
                """SELECT COUNT(*) AS total,
                          SUM(CASE WHEN enabled = 1 THEN 1 ELSE 0 END) AS enabled,
                          SUM(CASE WHEN source_status = 'ok' THEN 1 ELSE 0 END) AS ok,
                          SUM(CASE WHEN source_status IN ('error', 'no_access', 'flood_wait') THEN 1 ELSE 0 END) AS failed,
                          COALESCE(SUM(processed_messages), 0) AS processed,
                          COALESCE(SUM(matched_messages), 0) AS matched,
                          MAX(last_success_at) AS last_success
                   FROM telegram_sources"""
            ).fetchone()
            msgs = conn.execute("SELECT COUNT(*) AS c, COALESCE(SUM(matched), 0) AS m FROM telegram_messages").fetchone()
        return {
            "total": int(row["total"] or 0), "enabled": int(row["enabled"] or 0), "ok": int(row["ok"] or 0),
            "failed": int(row["failed"] or 0), "processed": int(row["processed"] or 0),
            "matched": int(row["matched"] or 0), "last_success_at": from_iso(row["last_success"]),
            "ledger_total": int(msgs["c"] or 0), "ledger_matched": int(msgs["m"] or 0),
        }


# ---------------------------------------------------------------------------
# Keyword dictionary (SQLite)
# ---------------------------------------------------------------------------

def _row_to_keyword(row: Any) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "kind": row["kind"],
        "value": row["value"],
        "language": row["language"] or "ru",
        "enabled": bool(row["enabled"]),
        "is_default": bool(row["is_default"]),
        "created_at": row["created_at"],
    }


def list_keywords(repo: Database, *, kind: str | None = None, enabled_only: bool = False) -> list[dict[str, Any]]:
    sql = "SELECT * FROM telegram_keywords WHERE 1=1"
    args: list[Any] = []
    if kind:
        sql += " AND kind = ?"
        args.append(kind)
    if enabled_only:
        sql += " AND enabled = 1"
    sql += " ORDER BY kind DESC, id ASC"
    with repo.connect() as conn:
        return [_row_to_keyword(r) for r in conn.execute(sql, args).fetchall()]


def _insert_keyword(
    repo: Database, kind: str, value: str, language: str, *, is_default: bool = False, ignore_existing: bool = True
) -> bool:
    now = to_iso(utcnow())
    with repo.transaction() as conn:
        existing = conn.execute(
            "SELECT id FROM telegram_keywords WHERE kind = ? AND value = ?", (kind, value)
        ).fetchone()
        if existing is not None:
            if ignore_existing:
                return False
            raise KeywordError(f"Такой {'хэштег' if kind == 'hashtag' else 'фраза'} уже есть в словаре: «{value}».")
        conn.execute(
            "INSERT INTO telegram_keywords (kind, value, language, enabled, is_default, created_at) VALUES (?, ?, ?, 1, ?, ?)",
            (kind, value, language, 1 if is_default else 0, now),
        )
        return True


def ensure_default_keywords(repo: Database) -> int:
    """Seed the editable dictionary once (a user may delete everything afterwards)."""
    if repo.get_setting(KEYWORDS_SEEDED) == "1":
        return 0
    return restore_default_keywords(repo)


def restore_default_keywords(repo: Database) -> int:
    inserted = 0
    for value, lang in DEFAULT_HASHTAGS:
        if _insert_keyword(repo, "hashtag", normalize_hashtag(value), lang, is_default=True, ignore_existing=True):
            inserted += 1
    for value, lang in DEFAULT_PHRASES:
        if _insert_keyword(repo, "phrase", normalize_phrase(value), lang, is_default=True, ignore_existing=True):
            inserted += 1
    repo.set_setting(KEYWORDS_SEEDED, "1")
    return inserted


def add_keyword(repo: Database, value: str, *, kind: str | None = None, language: str | None = None) -> dict[str, Any]:
    kind = kind or detect_kind(value)
    if kind == "hashtag":
        norm = normalize_hashtag(value)
    elif kind == "phrase":
        norm = normalize_phrase(value)
    else:
        raise KeywordError("Тип ключевого слова должен быть hashtag или phrase.")
    if language is None:
        language = "ru" if any("\u0400" <= ch <= "\u04FF" for ch in norm) else "en"
    if not _insert_keyword(repo, kind, norm, language, is_default=False, ignore_existing=False):
        raise KeywordError("Не удалось добавить ключевое слово.")
    with repo.connect() as conn:
        row = conn.execute("SELECT * FROM telegram_keywords WHERE kind = ? AND value = ?", (kind, norm)).fetchone()
        return _row_to_keyword(row)


def remove_keyword(repo: Database, keyword_id: int) -> bool:
    with repo.transaction() as conn:
        cur = conn.execute("DELETE FROM telegram_keywords WHERE id = ?", (int(keyword_id),))
        return cur.rowcount > 0


def set_keyword_enabled(repo: Database, keyword_id: int, enabled: bool) -> bool:
    with repo.transaction() as conn:
        cur = conn.execute(
            "UPDATE telegram_keywords SET enabled = ? WHERE id = ?", (1 if enabled else 0, int(keyword_id))
        )
        return cur.rowcount > 0


KEY_SOURCES_SEEDED = "telegram_sources_seeded_v1"


def bootstrap_telegram_sources(settings: Settings, repo: Database) -> int:
    """First run only: import public_channels from config/sources.json into the DB table.

    A seeded flag prevents default channels from reappearing after the user
    deleted them from the «Telegram-источники» section.
    """
    store = TelegramSourceStore(repo)
    if store.count() > 0 or repo.get_setting(KEY_SOURCES_SEEDED) == "1":
        return 0
    cfg = settings.source_cfg("telegram")
    raw = cfg.get("public_channels") or []
    added = 0
    for item in raw:
        if isinstance(item, str):
            username, label = item, ""
        elif isinstance(item, dict):
            username, label = str(item.get("username") or ""), str(item.get("label") or "")
        else:
            continue
        name = clean_username(username)
        if not name:
            continue
        try:
            store.add_source(username=name, title=label or name, link=telegram_message_url(name))
            added += 1
        except TelegramSourceError:
            pass
    repo.set_setting(KEY_SOURCES_SEEDED, "1")
    return added
