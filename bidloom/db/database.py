"""SQLite repository: schema, dedupe, leads, replies, feedback, runs, settings."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Iterator

from ..contact_policy import evaluate_contact
from ..source_policy import excluded_source_keys, main_source_keys
from ..models import (
    FEEDBACK_WEIGHTS,
    ContactInfo,
    ContactStatus,
    FeedbackKind,
    FeedbackRecord,
    LeadAnalysis,
    LeadCard,
    LeadFilters,
    LeadStatus,
    LeadType,
    RawPost,
    ReplyDraft,
    ReplyVariant,
    ScoreBreakdown,
    Urgency,
)
from ..utils import (
    budget_to_rub,
    canonicalize_url,
    content_hash,
    detect_language,
    ensure_utc,
    from_iso,
    hamming_distance,
    jaccard,
    parse_json_dict,
    parse_json_list,
    simhash64,
    squeeze,
    to_iso,
    tokens,
    truncate,
    utcnow,
)

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


class Database:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    # ------------------------------------------------------------------ core
    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 30000")
        try:
            yield conn
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except Exception:
                conn.execute("ROLLBACK")
                raise
            else:
                conn.execute("COMMIT")

    def init_schema(self) -> None:
        schema = SCHEMA_PATH.read_text(encoding="utf-8")
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            try:
                current_version = int(conn.execute("PRAGMA user_version").fetchone()[0] or 0)
            except Exception:
                current_version = 0
            conn.executescript(schema)
            self._migrate(conn, current_version)
            conn.execute("PRAGMA user_version = 5")

    @staticmethod
    def exclusion_reason(
        source: str | None,
        language: str | None,
        budget_stated: Any,
        budget_currency: str | None,
        lead_type: str | None,
    ) -> str | None:
        """Hard v5 rules: return why a lead must be excluded, or None if allowed."""
        from ..source_policy import is_main_source

        if not is_main_source(source or ""):
            return "source_not_main"
        if (language or "other") not in ("ru", "en"):
            return "language_not_ru_en"
        if int(budget_stated or 0) and (budget_currency or "").upper() not in ("RUB", "USD"):
            return "currency_not_supported"
        if (lead_type or "") == "vacancy":
            return "vacancy"
        return None

    @staticmethod
    def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
        return {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}

    def _migrate(self, conn: sqlite3.Connection, from_version: int = 0) -> None:
        """Idempotent migrations for databases created by earlier versions."""
        lead_cols = self._columns(conn, "leads")
        added_lead_cols = False
        added_direct = False
        added_excluded_col = False
        for name, ddl in (
            ("lead_type", "TEXT NOT NULL DEFAULT 'unknown'"),
            ("country", "TEXT"),
            ("contact_status", "TEXT NOT NULL DEFAULT 'not_found'"),
            ("budget_rub_estimate", "REAL"),
            ("specialist", "TEXT"),
            ("deadline", "TEXT"),
            ("requirements_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("direct_contact", "INTEGER NOT NULL DEFAULT 0"),
            ("excluded_reason", "TEXT"),
        ):
            if name not in lead_cols:
                conn.execute(f"ALTER TABLE leads ADD COLUMN {name} {ddl}")
                added_lead_cols = True
                if name == "direct_contact":
                    added_direct = True
                if name == "excluded_reason":
                    added_excluded_col = True
        reply_cols = self._columns(conn, "replies")
        if "style" not in reply_cols:
            conn.execute("ALTER TABLE replies ADD COLUMN style TEXT NOT NULL DEFAULT 'detailed'")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS reply_variants (
                lead_id INTEGER NOT NULL REFERENCES leads(id) ON DELETE CASCADE,
                style TEXT NOT NULL,
                language TEXT NOT NULL DEFAULT 'ru',
                body TEXT NOT NULL,
                generator TEXT NOT NULL DEFAULT 'template',
                updated_at TEXT NOT NULL,
                PRIMARY KEY (lead_id, style)
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL,
                level TEXT NOT NULL DEFAULT 'info',
                lead_id INTEGER,
                message TEXT NOT NULL,
                meta_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_leads_type ON leads(lead_type);
            CREATE INDEX IF NOT EXISTS idx_leads_country ON leads(country);
            CREATE INDEX IF NOT EXISTS idx_leads_contact_status ON leads(contact_status);
            CREATE INDEX IF NOT EXISTS idx_leads_budget_rub ON leads(budget_rub_estimate);
            CREATE INDEX IF NOT EXISTS idx_leads_direct_contact ON leads(direct_contact);
            CREATE INDEX IF NOT EXISTS idx_events_created ON events(created_at);
            CREATE INDEX IF NOT EXISTS idx_events_level ON events(level);
            CREATE TABLE IF NOT EXISTS telegram_sources (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL DEFAULT 'unknown',
                username TEXT,
                invite_hash TEXT,
                chat_id INTEGER,
                internal_id INTEGER,
                title TEXT NOT NULL DEFAULT '',
                link TEXT NOT NULL DEFAULT '',
                enabled INTEGER NOT NULL DEFAULT 1,
                source_status TEXT NOT NULL DEFAULT 'new',
                last_check_at TEXT,
                last_success_at TEXT,
                last_error TEXT,
                processed_messages INTEGER NOT NULL DEFAULT 0,
                matched_messages INTEGER NOT NULL DEFAULT 0,
                last_message_id INTEGER NOT NULL DEFAULT 0,
                relevance_score REAL,
                added_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_tg_sources_username ON telegram_sources(username);
            CREATE INDEX IF NOT EXISTS idx_tg_sources_chat ON telegram_sources(chat_id);
            CREATE TABLE IF NOT EXISTS telegram_keywords (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL,
                value TEXT NOT NULL,
                language TEXT NOT NULL DEFAULT 'ru',
                enabled INTEGER NOT NULL DEFAULT 1,
                is_default INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                UNIQUE (kind, value)
            );
            CREATE TABLE IF NOT EXISTS telegram_messages (
                source_id INTEGER NOT NULL REFERENCES telegram_sources(id) ON DELETE CASCADE,
                message_id INTEGER NOT NULL,
                matched INTEGER NOT NULL DEFAULT 0,
                lead_id INTEGER,
                processed_at TEXT NOT NULL,
                PRIMARY KEY (source_id, message_id)
            );
            CREATE INDEX IF NOT EXISTS idx_tg_messages_lead ON telegram_messages(lead_id);
            """
        )
        if added_lead_cols:
            # Backfill old rows using the data we already have (no invention).
            rows = conn.execute("SELECT id, is_commercial, contact_json, budget_min, budget_max, budget_currency FROM leads").fetchall()
            for row in rows:
                contact = ContactInfo.model_validate(parse_json_dict(row["contact_json"]))
                rub = budget_to_rub(row["budget_min"], row["budget_max"], row["budget_currency"])
                lead_type = LeadType.ORDER.value if row["is_commercial"] else LeadType.UNKNOWN.value
                conn.execute(
                    """UPDATE leads SET lead_type = CASE WHEN lead_type = 'unknown' THEN ? ELSE lead_type END,
                              contact_status = ?, budget_rub_estimate = COALESCE(budget_rub_estimate, ?)
                       WHERE id = ?""",
                    (lead_type, contact.contact_status, rub, row["id"]),
                )
        if from_version < 4 or added_direct:
            # v4: strict direct-contact flag, content-based language (ru/en/other),
            # RUB-only budget estimate (no cross-currency conversion). Contacts are
            # re-extracted from the saved publication (raw_json included), so old
            # Telegram group posts (chat_kind=group) become direct while broadcast
            # channel posts do not.
            from ..ai.contacts import extract_contacts

            rows = conn.execute(
                """SELECT l.id AS lead_id, p.id AS post_id, p.source, p.source_label,
                          p.external_id, p.url, p.title, p.body, p.published_at,
                          p.fetched_at, p.author_name, p.author_username, p.author_url,
                          p.community, p.is_order_listing, p.allow_external_ai, p.raw_json,
                          l.budget_min, l.budget_max, l.budget_currency, l.contact_json
                   FROM leads l JOIN posts p ON p.id = l.post_id"""
            ).fetchall()
            for row in rows:
                raw_post = RawPost(
                    source=row["source"],
                    source_label=row["source_label"],
                    external_id=row["external_id"],
                    url=row["url"],
                    title=row["title"] or "",
                    body=row["body"] or "",
                    published_at=from_iso(row["published_at"]),
                    fetched_at=from_iso(row["fetched_at"]) or utcnow(),
                    author_name=row["author_name"],
                    author_username=row["author_username"],
                    author_url=row["author_url"],
                    community=row["community"],
                    is_order_listing=bool(row["is_order_listing"]),
                    allow_external_ai=bool(row["allow_external_ai"]),
                    raw=parse_json_dict(row["raw_json"]),
                )
                if (row["title"] or "").strip() or (row["body"] or "").strip():
                    contact = extract_contacts(raw_post)
                else:
                    # Legacy rows without stored publication text keep what was
                    # saved before (nothing to re-extract from).
                    contact = ContactInfo.model_validate(parse_json_dict(row["contact_json"]))
                direct = 1 if evaluate_contact(raw_post.source, contact).direct_contact else 0
                rub = budget_to_rub(row["budget_min"], row["budget_max"], row["budget_currency"])
                lang = detect_language(f"{row['title'] or ''}\n{row['body'] or ''}")
                conn.execute(
                    """UPDATE leads SET contact_json = ?, contact_status = ?, direct_contact = ?,
                              budget_rub_estimate = ?, language = ? WHERE id = ?""",
                    (contact.model_dump_json(), contact.contact_status, direct, rub, lang, row["lead_id"]),
                )
                conn.execute("UPDATE posts SET detected_language = ? WHERE id = ?", (lang, row["post_id"]))
        if from_version < 5 or added_excluded_col:
            # v5: move unsuitable legacy leads to status='excluded' (no deletion),
            # keeping the useful publication/lead data intact.
            rows = conn.execute(
                """SELECT l.id AS lead_id, l.status, l.excluded_reason, l.language, l.lead_type,
                          l.budget_stated, l.budget_currency, p.source
                   FROM leads l JOIN posts p ON p.id = l.post_id"""
            ).fetchall()
            now = to_iso(utcnow())
            for row in rows:
                reason = self.exclusion_reason(
                    row["source"], row["language"], row["budget_stated"],
                    row["budget_currency"], row["lead_type"],
                )
                if reason:
                    conn.execute(
                        "UPDATE leads SET status = ?, excluded_reason = ?, updated_at = ? WHERE id = ?",
                        (LeadStatus.EXCLUDED.value, reason, now, row["lead_id"]),
                    )
                elif row["status"] == LeadStatus.EXCLUDED.value and not row["excluded_reason"]:
                    conn.execute(
                        "UPDATE leads SET excluded_reason = 'manual' WHERE id = ?", (row["lead_id"],)
                    )

    # ------------------------------------------------------------- posts
    def insert_post(self, post: RawPost) -> tuple[int, bool]:
        """Insert a post unless it duplicates an existing one.

        Returns (post_id, created). Duplicate checks:
          1. canonical URL (tracking parameters removed)
          2. (source, external_id)
          3. exact normalized content hash
          4. near-duplicate SimHash + token Jaccard among recent posts
        """
        url = canonicalize_url(post.url)
        if not url:
            url = f"urn:bidloom:{post.source}:{post.external_id}"
        body = post.full_text
        c_hash = content_hash(post.title, post.body)
        s_hash = simhash64(body)
        lang = post.language or detect_language(body)
        now = utcnow()

        with self.transaction() as conn:
            row = conn.execute(
                """SELECT id FROM posts
                   WHERE canonical_url = ? OR content_hash = ?
                      OR (source = ? AND external_id = ?)
                   LIMIT 1""",
                (url, c_hash, post.source, post.external_id),
            ).fetchone()
            if row:
                return int(row["id"]), False

            if s_hash:
                cutoff = to_iso(now - timedelta(days=120))
                candidates = conn.execute(
                    """SELECT id, title, body, simhash FROM posts
                       WHERE simhash != '' AND fetched_at >= ? AND source != ?
                       ORDER BY id DESC LIMIT 600""",
                    (cutoff, post.source),
                ).fetchall()
                new_tokens = set(tokens(body))
                if new_tokens:
                    for cand in candidates:
                        if hamming_distance(s_hash, cand["simhash"]) <= 8:
                            old_tokens = set(tokens(f"{cand['title']} {cand['body']}"))
                            if jaccard(new_tokens, old_tokens) >= 0.72:
                                return int(cand["id"]), False

            cur = conn.execute(
                """INSERT INTO posts (
                       source, source_label, external_id, url, canonical_url,
                       content_hash, simhash, title, body, author_name,
                       author_username, author_url, community, published_at,
                       fetched_at, detected_language, is_order_listing,
                       allow_external_ai, raw_json, processing_status, created_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)""",
                (
                    post.source,
                    post.source_label,
                    str(post.external_id),
                    post.url,
                    url,
                    c_hash,
                    s_hash,
                    post.title,
                    post.body,
                    post.author_name,
                    post.author_username,
                    post.author_url,
                    post.community,
                    to_iso(post.published_at),
                    to_iso(post.fetched_at or now),
                    lang,
                    1 if post.is_order_listing else 0,
                    1 if post.allow_external_ai else 0,
                    json.dumps(post.raw or {}, ensure_ascii=False, default=str),
                    to_iso(now),
                ),
            )
            return int(cur.lastrowid), True

    def refresh_post_content(self, post: RawPost) -> bool:
        """Update an existing post when the same publication was edited.

        Only exact identity matches are updated (canonical URL or source+external_id);
        near-duplicates from other sources are never overwritten. Returns True when
        content actually changed and the post needs re-analysis. User state
        (status, favorite, replies, feedback, notified_at) is preserved by save_lead.
        """
        url = canonicalize_url(post.url) or f"urn:bidloom:{post.source}:{post.external_id}"
        body = post.full_text
        c_hash = content_hash(post.title, post.body)
        s_hash = simhash64(body)
        lang = post.language or detect_language(body)
        now = utcnow()
        with self.transaction() as conn:
            row = conn.execute(
                """SELECT id, content_hash FROM posts
                   WHERE canonical_url = ? OR (source = ? AND external_id = ?)
                   ORDER BY CASE WHEN canonical_url = ? THEN 0 ELSE 1 END LIMIT 1""",
                (url, post.source, str(post.external_id), url),
            ).fetchone()
            if not row or row["content_hash"] == c_hash:
                return False
            conn.execute(
                """UPDATE posts SET title = ?, body = ?, content_hash = ?, simhash = ?,
                          author_name = COALESCE(?, author_name), author_username = COALESCE(?, author_username),
                          author_url = COALESCE(?, author_url), community = COALESCE(?, community),
                          published_at = COALESCE(?, published_at), fetched_at = ?,
                          detected_language = ?, raw_json = ?, processing_status = 'pending',
                          processing_error = NULL
                   WHERE id = ?""",
                (
                    post.title, post.body, c_hash, s_hash, post.author_name, post.author_username,
                    post.author_url, post.community, to_iso(post.published_at), to_iso(post.fetched_at or now),
                    lang, json.dumps(post.raw or {}, ensure_ascii=False, default=str), int(row["id"]),
                ),
            )
            return True

    def get_post(self, post_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
            return dict(row) if row else None

    def post_to_raw(self, post_id: int) -> RawPost | None:
        row = self.get_post(post_id)
        if not row:
            return None
        return RawPost(
            source=row["source"],
            source_label=row["source_label"],
            external_id=row["external_id"],
            url=row["url"],
            title=row["title"],
            body=row["body"],
            published_at=from_iso(row["published_at"]),
            fetched_at=from_iso(row["fetched_at"]) or utcnow(),
            author_name=row["author_name"],
            author_username=row["author_username"],
            author_url=row["author_url"],
            community=row["community"],
            language=row["detected_language"],
            is_order_listing=bool(row["is_order_listing"]),
            allow_external_ai=bool(row["allow_external_ai"]),
            raw=parse_json_dict(row["raw_json"]),
        )

    def mark_post_processed(self, post_id: int, error: str | None = None) -> None:
        with self.transaction() as conn:
            conn.execute(
                "UPDATE posts SET processing_status = ?, processing_error = ? WHERE id = ?",
                ("error" if error else "processed", truncate(error or "", 500) if error else None, post_id),
            )

    # -------------------------------------------------------------- leads
    @staticmethod
    def _lead_values(analysis: LeadAnalysis, breakdown: ScoreBreakdown, contact: ContactInfo) -> dict[str, Any]:
        return {
            "base_score": round(float(breakdown.base_total), 2),
            "score": round(float(breakdown.total), 2),
            "score_breakdown_json": breakdown.model_dump_json(),
            "feedback_adjustment": round(float(breakdown.feedback_adjustment), 2),
            "is_commercial": 1 if analysis.is_commercial_request else 0,
            "lead_type": analysis.lead_type.value if hasattr(analysis.lead_type, "value") else str(analysis.lead_type),
            "direct_contact": 1 if analysis.direct_contact else 0,
            "country": analysis.country or None,
            "contact_status": contact.contact_status,
            "budget_rub_estimate": budget_to_rub(analysis.budget.min, analysis.budget.max, analysis.budget.currency),
            "service_category": analysis.service_category.value,
            "service_label": analysis.service_label,
            "task_summary": analysis.task_summary,
            "specialist": analysis.specialist,
            "deadline": analysis.deadline,
            "requirements_json": json.dumps(analysis.requirements, ensure_ascii=False),
            "intent_score": round(analysis.intent_score, 3),
            "specificity_score": round(analysis.specificity_score, 3),
            "budget_stated": 1 if analysis.budget.stated else 0,
            "budget_min": analysis.budget.min,
            "budget_max": analysis.budget.max,
            "budget_currency": analysis.budget.currency,
            "budget_evidence": analysis.budget.evidence,
            "urgency": analysis.urgency.value,
            "urgency_score": round(analysis.urgency_score, 3),
            "complexity": analysis.complexity.value,
            "feasibility_score": round(analysis.feasibility_score, 3),
            "estimated_revenue_min": analysis.estimated_revenue.min,
            "estimated_revenue_max": analysis.estimated_revenue.max,
            "estimated_revenue_currency": analysis.estimated_revenue.currency,
            "recommended_service": analysis.recommended_service,
            "language": analysis.language,
            "facts_json": json.dumps(analysis.facts, ensure_ascii=False),
            "assumptions_json": json.dumps(analysis.assumptions, ensure_ascii=False),
            "red_flags_json": json.dumps(analysis.red_flags, ensure_ascii=False),
            "reasoning": analysis.reasoning,
            "analyzer": analysis.analyzer,
            "confidence": round(analysis.confidence, 3),
            "contact_json": contact.model_dump_json(),
        }

    def save_lead(
        self,
        post_id: int,
        analysis: LeadAnalysis,
        breakdown: ScoreBreakdown,
        contact: ContactInfo,
    ) -> int:
        values = self._lead_values(analysis, breakdown, contact)
        now = to_iso(utcnow())
        with self.transaction() as conn:
            post_row = conn.execute("SELECT source FROM posts WHERE id = ?", (post_id,)).fetchone()
            reason = self.exclusion_reason(
                post_row["source"] if post_row else "",
                values.get("language"),
                values.get("budget_stated", 0),
                values.get("budget_currency"),
                values.get("lead_type"),
            )
            initial_status = LeadStatus.EXCLUDED.value if reason else LeadStatus.NEW.value
            existing = conn.execute(
                "SELECT id, status, excluded_reason FROM leads WHERE post_id = ?", (post_id,)
            ).fetchone()
            if existing:
                lead_id = int(existing["id"])
                assignments = ", ".join(f"{k} = ?" for k in values)
                if reason:
                    new_status, new_reason = LeadStatus.EXCLUDED.value, reason
                elif existing["status"] == LeadStatus.EXCLUDED.value and existing["excluded_reason"]:
                    new_status, new_reason = LeadStatus.NEW.value, None
                else:
                    new_status, new_reason = existing["status"], existing["excluded_reason"]
                conn.execute(
                    f"UPDATE leads SET {assignments}, status = ?, excluded_reason = ?, updated_at = ? WHERE id = ?",
                    (*values.values(), new_status, new_reason, now, lead_id),
                )
                return lead_id
            cols = ["post_id", *values.keys(), "status", "excluded_reason", "is_favorite", "discovered_at", "updated_at"]
            vals = [post_id, *values.values(), initial_status, reason, 0, now, now]
            placeholders = ", ".join("?" for _ in cols)
            cur = conn.execute(
                f"INSERT INTO leads ({', '.join(cols)}) VALUES ({placeholders})",
                vals,
            )
            return int(cur.lastrowid)

    # ------------------------------------------------------------- replies
    def save_reply(
        self,
        lead_id: int,
        language: str,
        body: str,
        generator: str,
        *,
        style: str = "detailed",
        is_user_edited: bool = False,
        only_if_absent: bool = False,
    ) -> ReplyDraft:
        now = to_iso(utcnow())
        with self.transaction() as conn:
            existing = conn.execute("SELECT * FROM replies WHERE lead_id = ?", (lead_id,)).fetchone()
            if existing and only_if_absent:
                return self._row_to_reply(existing)
            if existing:
                if is_user_edited:
                    conn.execute(
                        """UPDATE replies SET body = ?, generator = ?, style = ?, is_user_edited = 1, updated_at = ?
                           WHERE lead_id = ?""",
                        (body, generator, style, now, lead_id),
                    )
                else:
                    conn.execute(
                        """UPDATE replies SET language = ?, body = ?, generator = ?, style = ?,
                                  is_user_edited = 0, created_at = ?, updated_at = ?
                           WHERE lead_id = ?""",
                        (language, body, generator, style, now, now, lead_id),
                    )
            else:
                conn.execute(
                    """INSERT INTO replies (lead_id, language, body, generator, style, is_user_edited, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (lead_id, language, body, generator, style, 1 if is_user_edited else 0, now, now),
                )
            conn.execute(
                """INSERT INTO reply_variants (lead_id, style, language, body, generator, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(lead_id, style) DO UPDATE SET
                       language = excluded.language, body = excluded.body,
                       generator = excluded.generator, updated_at = excluded.updated_at""",
                (lead_id, style, language, body, generator, now),
            )
            row = conn.execute("SELECT * FROM replies WHERE lead_id = ?", (lead_id,)).fetchone()
            return self._row_to_reply(row)

    @staticmethod
    def _row_to_reply(row: sqlite3.Row) -> ReplyDraft:
        keys = row.keys()
        return ReplyDraft(
            id=row["id"],
            lead_id=row["lead_id"],
            language=row["language"],
            body=row["body"],
            generator=row["generator"],
            style=(row["style"] if "style" in keys and row["style"] else "detailed"),
            is_user_edited=bool(row["is_user_edited"]),
            created_at=from_iso(row["created_at"]),
            updated_at=from_iso(row["updated_at"]),
        )

    def get_reply(self, lead_id: int) -> ReplyDraft | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM replies WHERE lead_id = ?", (lead_id,)).fetchone()
            return self._row_to_reply(row) if row else None

    def save_reply_variants(self, lead_id: int, variants: list[ReplyVariant], *, only_if_absent: bool = False) -> int:
        """Persist generated reply variants. Returns number of stored rows."""
        now = to_iso(utcnow())
        stored = 0
        with self.transaction() as conn:
            for variant in variants:
                existing = conn.execute(
                    "SELECT 1 FROM reply_variants WHERE lead_id = ? AND style = ?", (lead_id, variant.style)
                ).fetchone()
                if existing and only_if_absent:
                    continue
                conn.execute(
                    """INSERT INTO reply_variants (lead_id, style, language, body, generator, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?)
                       ON CONFLICT(lead_id, style) DO UPDATE SET
                           language = excluded.language, body = excluded.body,
                           generator = excluded.generator, updated_at = excluded.updated_at""",
                    (lead_id, variant.style, variant.language, variant.body, variant.generator, now),
                )
                stored += 1
        return stored

    def get_reply_variants(self, lead_id: int) -> list[ReplyVariant]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM reply_variants WHERE lead_id = ? ORDER BY CASE style WHEN 'short' THEN 0 WHEN 'detailed' THEN 1 WHEN 'business' THEN 2 WHEN 'friendly' THEN 3 ELSE 4 END",
                (lead_id,),
            ).fetchall()
            return [
                ReplyVariant(
                    lead_id=r["lead_id"], style=r["style"], language=r["language"],
                    body=r["body"], generator=r["generator"], updated_at=from_iso(r["updated_at"]),
                )
                for r in rows
            ]

    # ------------------------------------------------------------ feedback
    def add_feedback(self, lead_id: int, kind: str | FeedbackKind, note: str = "") -> FeedbackRecord:
        kind_value = kind.value if isinstance(kind, FeedbackKind) else FeedbackKind(str(kind)).value
        weight = FEEDBACK_WEIGHTS[kind_value]
        now = to_iso(utcnow())
        with self.transaction() as conn:
            cur = conn.execute(
                "INSERT INTO feedback (lead_id, kind, note, weight, created_at) VALUES (?, ?, ?, ?, ?)",
                (lead_id, kind_value, note.strip(), weight, now),
            )
            row = conn.execute("SELECT * FROM feedback WHERE id = ?", (cur.lastrowid,)).fetchone()
            return FeedbackRecord(
                id=row["id"],
                lead_id=row["lead_id"],
                kind=FeedbackKind(row["kind"]),
                note=row["note"],
                weight=row["weight"],
                created_at=from_iso(row["created_at"]),
            )

    def list_feedback(self, lead_id: int) -> list[FeedbackRecord]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM feedback WHERE lead_id = ? ORDER BY id ASC", (lead_id,)
            ).fetchall()
            return [
                FeedbackRecord(
                    id=r["id"],
                    lead_id=r["lead_id"],
                    kind=FeedbackKind(r["kind"]),
                    note=r["note"],
                    weight=r["weight"],
                    created_at=from_iso(r["created_at"]),
                )
                for r in rows
            ]

    def apply_feature_updates(self, updates: dict[str, float]) -> None:
        if not updates:
            return
        now = to_iso(utcnow())
        with self.transaction() as conn:
            for feature, delta in updates.items():
                good = max(delta, 0.0)
                bad = max(-delta, 0.0)
                conn.execute(
                    """INSERT INTO feature_stats (feature, good, bad, updated_at)
                       VALUES (?, ?, ?, ?)
                       ON CONFLICT(feature) DO UPDATE SET
                           good = good + excluded.good,
                           bad = bad + excluded.bad,
                           updated_at = excluded.updated_at""",
                    (feature, good, bad, now),
                )

    def list_feature_stats(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM feature_stats ORDER BY feature").fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            good, bad = float(r["good"]), float(r["bad"])
            total = good + bad
            result.append(
                {
                    "feature": r["feature"],
                    "good": round(good, 2),
                    "bad": round(bad, 2),
                    "samples": round(total, 2),
                    "good_share": round(good / total, 3) if total else 0.5,
                    "updated_at": r["updated_at"],
                }
            )
        return result

    def clear_feature_stats(self) -> None:
        with self.transaction() as conn:
            conn.execute("DELETE FROM feature_stats")

    # -------------------------------------------------------------- views
    _BASE_SELECT = """
        SELECT l.*,
               p.source AS p_source, p.source_label AS p_source_label,
               p.external_id AS p_external_id, p.url AS p_url,
               p.canonical_url AS p_canonical_url, p.title AS p_title,
               p.body AS p_body, p.author_name AS p_author_name,
               p.author_username AS p_author_username, p.author_url AS p_author_url,
               p.community AS p_community, p.published_at AS p_published_at,
               p.fetched_at AS p_fetched_at, p.detected_language AS p_detected_language,
               p.is_order_listing AS p_is_order_listing,
               p.allow_external_ai AS p_allow_external_ai,
               r.id AS r_id, r.language AS r_language, r.body AS r_body,
               r.generator AS r_generator, r.style AS r_style, r.is_user_edited AS r_is_user_edited,
               r.created_at AS r_created_at, r.updated_at AS r_updated_at
        FROM leads l
        JOIN posts p ON p.id = l.post_id
        LEFT JOIN replies r ON r.lead_id = l.id
    """

    def _fetch_cards(
        self,
        where: str = "1=1",
        params: list[Any] | tuple[Any, ...] = (),
        *,
        order_by: str = "l.score DESC, l.discovered_at DESC",
        limit: int | None = None,
        offset: int = 0,
    ) -> list[LeadCard]:
        sql = f"{self._BASE_SELECT} WHERE {where} ORDER BY {order_by}"
        args: list[Any] = list(params)
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            args.extend([int(limit), int(offset)])
        with self.connect() as conn:
            rows = conn.execute(sql, args).fetchall()
            cards = [self._row_to_card(row) for row in rows]
            if cards:
                ids = [c.id for c in cards]
                placeholders = ",".join("?" for _ in ids)
                fb_rows = conn.execute(
                    f"SELECT * FROM feedback WHERE lead_id IN ({placeholders}) ORDER BY id ASC",
                    ids,
                ).fetchall()
                grouped: dict[int, list[FeedbackRecord]] = {}
                for r in fb_rows:
                    grouped.setdefault(int(r["lead_id"]), []).append(
                        FeedbackRecord(
                            id=r["id"],
                            lead_id=r["lead_id"],
                            kind=FeedbackKind(r["kind"]),
                            note=r["note"],
                            weight=r["weight"],
                            created_at=from_iso(r["created_at"]),
                        )
                    )
                variant_rows = conn.execute(
                    f"SELECT * FROM reply_variants WHERE lead_id IN ({placeholders})", ids
                ).fetchall()
                variants_grouped: dict[int, list[ReplyVariant]] = {}
                for vr in variant_rows:
                    variants_grouped.setdefault(int(vr["lead_id"]), []).append(
                        ReplyVariant(
                            lead_id=vr["lead_id"], style=vr["style"], language=vr["language"],
                            body=vr["body"], generator=vr["generator"], updated_at=from_iso(vr["updated_at"]),
                        )
                    )
                for card in cards:
                    card.feedback = grouped.get(card.id, [])
                    card.variants = variants_grouped.get(card.id, [])
            return cards

    @staticmethod
    def _row_to_card(row: sqlite3.Row) -> LeadCard:
        reply = None
        if row["r_id"] is not None:
            reply = ReplyDraft(
                id=row["r_id"],
                lead_id=row["id"],
                language=row["r_language"] or "ru",
                body=row["r_body"] or "",
                generator=row["r_generator"] or "template",
                style=(row["r_style"] or "detailed"),
                is_user_edited=bool(row["r_is_user_edited"]),
                created_at=from_iso(row["r_created_at"]),
                updated_at=from_iso(row["r_updated_at"]),
            )
        contact = ContactInfo.model_validate(parse_json_dict(row["contact_json"]))
        is_commercial = bool(row["is_commercial"])
        return LeadCard(
            id=row["id"],
            post_id=row["post_id"],
            source=row["p_source"],
            source_label=row["p_source_label"],
            external_id=row["p_external_id"],
            url=row["p_url"],
            canonical_url=row["p_canonical_url"],
            title=row["p_title"] or "",
            body=row["p_body"] or "",
            author_name=row["p_author_name"],
            author_username=row["p_author_username"],
            author_url=row["p_author_url"],
            community=row["p_community"],
            published_at=from_iso(row["p_published_at"]),
            fetched_at=from_iso(row["p_fetched_at"]),
            detected_language=row["p_detected_language"],
            is_order_listing=bool(row["p_is_order_listing"]),
            allow_external_ai=bool(row["p_allow_external_ai"]),
            score=float(row["score"] or 0),
            base_score=float(row["base_score"] or 0),
            score_breakdown=parse_json_dict(row["score_breakdown_json"]),
            feedback_adjustment=float(row["feedback_adjustment"] or 0),
            is_commercial=is_commercial,
            lead_type=(row["lead_type"] or (LeadType.ORDER.value if is_commercial else LeadType.UNKNOWN.value)),
            direct_contact=bool(row["direct_contact"]) if "direct_contact" in row.keys() else False,
            country=row["country"],
            contact_status=(row["contact_status"] or contact.contact_status),
            budget_rub_estimate=row["budget_rub_estimate"],
            service_category=row["service_category"] or "none",
            service_label=row["service_label"] or "",
            task_summary=row["task_summary"] or "",
            specialist=row["specialist"],
            deadline=row["deadline"],
            requirements=parse_json_list(row["requirements_json"]),
            intent_score=float(row["intent_score"] or 0),
            specificity_score=float(row["specificity_score"] or 0),
            budget_stated=bool(row["budget_stated"]),
            budget_min=row["budget_min"],
            budget_max=row["budget_max"],
            budget_currency=row["budget_currency"],
            budget_evidence=row["budget_evidence"],
            urgency=row["urgency"] or Urgency.UNKNOWN.value,
            urgency_score=float(row["urgency_score"] or 0),
            complexity=row["complexity"] or "medium",
            feasibility_score=float(row["feasibility_score"] or 0),
            estimated_revenue_min=row["estimated_revenue_min"],
            estimated_revenue_max=row["estimated_revenue_max"],
            estimated_revenue_currency=row["estimated_revenue_currency"],
            recommended_service=row["recommended_service"] or "",
            language=row["language"] or "other",
            facts=parse_json_list(row["facts_json"]),
            assumptions=parse_json_list(row["assumptions_json"]),
            red_flags=parse_json_list(row["red_flags_json"]),
            reasoning=row["reasoning"] or "",
            analyzer=row["analyzer"] or "heuristics",
            confidence=float(row["confidence"] or 0),
            contact=contact,
            status=row["status"] or LeadStatus.NEW.value,
            is_favorite=bool(row["is_favorite"]),
            discovered_at=from_iso(row["discovered_at"]),
            processed_at=from_iso(row["processed_at"]),
            archived_at=from_iso(row["archived_at"]),
            notified_at=from_iso(row["notified_at"]),
            reply=reply,
        )

    @staticmethod
    def _visibility_parts(
        *,
        include_limited_sources: bool = False,
        only_ru_en: bool = True,
        include_unsupported_currency: bool = False,
        contact_group: str = "direct",
    ) -> tuple[list[str], list[Any]]:
        """Hard v5 visibility rules, always enforced (legacy bypass flags ignored):
        main sources only, RU/EN only, RUB/USD or no budget, non-excluded, non-vacancy.
        Direct contact is required except for the explicit 'no_contact' section."""
        where: list[str] = []
        params: list[Any] = []
        excluded = excluded_source_keys()
        if excluded:
            where.append(f"p.source NOT IN ({','.join('?' for _ in excluded)})")
            params.extend(excluded)
        where.append("COALESCE(NULLIF(l.language, ''), 'other') IN ('ru', 'en')")
        where.append("(l.budget_stated = 0 OR UPPER(COALESCE(l.budget_currency, '')) IN ('RUB', 'USD'))")
        where.append("l.status != 'excluded'")
        where.append("COALESCE(l.lead_type, '') != 'vacancy'")
        if contact_group == "none":
            where.append("l.direct_contact = 0")
        else:
            where.append("l.direct_contact = 1")
        return where, params

    @classmethod
    def _view_where(cls, view: str, *, min_show: float, best_min: float) -> tuple[str, list[Any]]:
        now = utcnow()
        pub = "COALESCE(p.published_at, l.discovered_at)"
        order = "l.is_commercial = 1 AND l.lead_type = 'order'"
        active = "l.status NOT IN ('archived', 'hidden', 'excluded')"
        budget_ok = "l.budget_stated = 1 AND UPPER(COALESCE(l.budget_currency, '')) IN ('RUB', 'USD')"

        def build(
            *,
            order_only: bool = True,
            noncommercial: bool = False,
            active_only: bool = True,
            contact: str = "direct",
            fresh_days: int | None = None,
            older_than_days: int | None = None,
            extra: str | None = None,
            language: str | None = None,
            source: str | None = None,
            source_not: str | None = None,
            budget: str | None = None,
            fit: float | None = None,
            score: float | None = None,
            status: str | None = None,
            favorite: bool = False,
            archived: bool = False,
            hidden: bool = False,
        ) -> tuple[str, list[Any]]:
            where: list[str] = []
            params: list[Any] = []
            if noncommercial:
                where.append("l.is_commercial = 0")
            elif order_only:
                where.append(order)
            if active_only:
                where.append(active)
            parts, pp = cls._visibility_parts(contact_group=contact)
            where.extend(parts)
            params.extend(pp)
            if archived:
                where.append("l.status = 'archived'")
            if hidden:
                where.append("l.status = 'hidden'")
            if favorite:
                where.append("l.is_favorite = 1")
            if status:
                where.append("l.status = ?")
                params.append(status)
            if language:
                where.append("l.language = ?")
                params.append(language)
            if source:
                where.append("p.source = ?")
                params.append(source)
            if source_not:
                where.append("p.source != ?")
                params.append(source_not)
            if budget == "stated":
                where.append(budget_ok)
            elif budget == "rub":
                where.append("l.budget_stated = 1 AND UPPER(COALESCE(l.budget_currency, '')) = 'RUB'")
            elif budget == "usd":
                where.append("l.budget_stated = 1 AND UPPER(COALESCE(l.budget_currency, '')) = 'USD'")
            elif budget == "not_stated":
                where.append("l.budget_stated = 0")
            if extra:
                where.append(extra)
            if fresh_days is not None:
                where.append(f"{pub} IS NOT NULL AND {pub} >= ?")
                params.append(to_iso(now - timedelta(days=int(fresh_days))))
            if older_than_days is not None:
                where.append(f"{pub} IS NOT NULL AND {pub} < ?")
                params.append(to_iso(now - timedelta(days=int(older_than_days))))
            if fit is not None:
                where.append("l.feasibility_score >= ?")
                params.append(float(fit))
            if score is not None:
                where.append("l.score >= ?")
                params.append(float(score))
            return "(" + " AND ".join(where) + ")", params

        fresh = dict(order_only=True, fresh_days=7)
        if view == "new":
            return build(**fresh, status="new", score=min_show, fit=0.35)
        if view == "best":
            return build(**fresh, score=best_min, fit=0.45)
        if view == "best_direct":
            return build(**fresh, score=best_min)
        if view == "today":
            return build(order_only=True, fresh_days=1)
        if view == "all":
            # Main list: commercial direct orders only, active, fresh 7 days.
            return build(order_only=True, active_only=True, fresh_days=7)
        if view == "all_leads":
            # Same strict visibility, but includes processed/archived user states.
            return build(order_only=True, active_only=False, fresh_days=7, extra="l.status != 'hidden'")
        if view == "telegram":
            return build(**fresh, source="telegram")
        if view == "telegram_budget":
            return build(**fresh, source="telegram", budget="stated")
        if view == "other":
            return build(**fresh, source_not="telegram", fit=0.35)
        if view == "budget":
            return build(**fresh, budget="stated")
        if view == "budget_rub":
            return build(**fresh, budget="rub")
        if view == "budget_usd":
            return build(**fresh, budget="usd")
        if view == "no_budget":
            return build(**fresh, budget="not_stated")
        if view == "ru":
            return build(**fresh, language="ru")
        if view == "en":
            return build(**fresh, language="en")
        if view == "no_contact":
            return build(**fresh, contact="none")
        if view == "old":
            return build(order_only=True, older_than_days=7)
        if view == "urgent":
            return build(**fresh, extra="l.urgency = 'high'", fit=0.35)
        if view == "replies":
            return build(**fresh, extra="r.id IS NOT NULL", fit=0.45)
        if view == "favorites":
            return build(order_only=False, active_only=True, favorite=True, fresh_days=None)
        if view == "archive":
            return build(order_only=False, active_only=False, archived=True, fresh_days=None)
        if view == "hidden":
            return build(order_only=False, active_only=False, hidden=True, fresh_days=None)
        if view == "commercial":
            return build(**fresh)
        if view == "processed":
            return build(order_only=False, active_only=False, status="processed", fresh_days=7)
        if view == "noncommercial":
            return build(noncommercial=True, active_only=True, fresh_days=7)
        raise ValueError(f"Unknown view: {view}")

    def query_view(
        self,
        view: str,
        *,
        min_show: float = 20.0,
        best_min: float = 60.0,
        search: str | None = None,
        sort: str = "score",
        limit: int | None = None,
        offset: int = 0,
    ) -> list[LeadCard]:
        where, params = self._view_where(view, min_show=min_show, best_min=best_min)
        if search and search.strip():
            q = f"%{search.strip()}%"
            where += """ AND (
                p.title LIKE ? OR p.body LIKE ? OR p.author_name LIKE ?
                OR p.author_username LIKE ? OR p.community LIKE ? OR l.task_summary LIKE ?
            )"""
            params.extend([q, q, q, q, q, q])
        orders = {
            "score": "l.score DESC, l.discovered_at DESC",
            "date": "l.discovered_at DESC, l.score DESC",
            "published": "COALESCE(p.published_at, l.discovered_at) DESC, l.score DESC",
            "budget": (
                "CASE WHEN l.budget_stated = 1 AND UPPER(COALESCE(l.budget_currency, '')) = 'RUB' THEN 0 "
                "WHEN l.budget_stated = 1 AND UPPER(COALESCE(l.budget_currency, '')) = 'USD' THEN 1 ELSE 2 END, "
                "COALESCE(l.budget_max, l.budget_min) DESC, l.score DESC"
            ),
        }
        return self._fetch_cards(
            where, params, order_by=orders.get(sort, orders["score"]), limit=limit, offset=offset
        )

    # ------------------------------------------------------ combined filters
    @staticmethod
    def _escape_like(value: str) -> str:
        return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

    @classmethod
    def _query_terms(cls, query: str) -> list[str]:
        parts = re.findall(r'"([^"]+)"|(\S+)', (query or "").strip())
        return [((a or b).strip()) for a, b in parts if (a or b).strip()]

    def search_leads(self, filters: LeadFilters | None = None) -> list[LeadCard]:
        """Combined filtering + phrase search + sorting. Every condition is AND-ed."""
        f = filters or LeadFilters()
        where: list[str] = ["1=1"]
        params: list[Any] = []

        if f.statuses:
            marks = ",".join("?" for _ in f.statuses)
            where.append(f"l.status IN ({marks})")
            params.extend(f.statuses)
        else:
            excluded: list[str] = []
            if not f.include_hidden:
                excluded.append("hidden")
            if not f.include_archived:
                excluded.append("archived")
            if excluded:
                marks = ",".join("?" for _ in excluded)
                where.append(f"l.status NOT IN ({marks})")
                params.extend(excluded)

        # Hard v5: main search shows commercial direct orders only.
        where.append("l.is_commercial = 1")
        where.append("l.lead_type = 'order'")

        # Hard v5: main sources only, RU/EN only, RUB/USD or no budget, non-vacancy,
        # status != 'excluded', direct contact only. Legacy bypass flags are ignored.
        excluded_src = excluded_source_keys()
        if excluded_src:
            where.append(f"p.source NOT IN ({','.join('?' for _ in excluded_src)})")
            params.extend(excluded_src)
        where.append("l.status != 'excluded'")
        where.append("COALESCE(l.lead_type, '') != 'vacancy'")
        where.append("(l.budget_stated = 0 OR UPPER(COALESCE(l.budget_currency, '')) IN ('RUB', 'USD'))")
        where.append("l.direct_contact = 1")

        def add_in(expr: str, values: list[str]) -> None:
            if values:
                marks = ",".join("?" for _ in values)
                where.append(f"{expr} IN ({marks})")
                params.extend(values)

        add_in("p.source", f.sources)
        allowed_langs = [x for x in f.languages if x in ("ru", "en")] if f.languages else []
        if allowed_langs:
            add_in("COALESCE(NULLIF(l.language, ''), 'other')", allowed_langs)
        else:
            where.append("COALESCE(NULLIF(l.language, ''), 'other') IN ('ru', 'en')")
        add_in("COALESCE(NULLIF(l.country, ''), 'unknown')", f.countries)
        add_in("l.service_category", f.services)
        add_in("l.lead_type", f.lead_types)
        add_in("l.urgency", f.urgencies)

        # v4/v5: only RUB and USD budgets; other currencies are never shown or converted.
        if f.budget == "stated":
            where.append("l.budget_stated = 1 AND UPPER(COALESCE(l.budget_currency, '')) IN ('RUB', 'USD')")
        elif f.budget == "rub":
            where.append("l.budget_stated = 1 AND UPPER(COALESCE(l.budget_currency, '')) = 'RUB'")
        elif f.budget == "usd":
            where.append("l.budget_stated = 1 AND UPPER(COALESCE(l.budget_currency, '')) = 'USD'")
        elif f.budget == "not_stated":
            where.append("l.budget_stated = 0")
        elif f.budget == "under_10k":
            where.append("l.budget_rub_estimate IS NOT NULL AND l.budget_rub_estimate < 10000")
        elif f.budget == "10k_50k":
            where.append("l.budget_rub_estimate >= 10000 AND l.budget_rub_estimate < 50000")
        elif f.budget == "50k_150k":
            where.append("l.budget_rub_estimate >= 50000 AND l.budget_rub_estimate < 150000")
        elif f.budget == "over_150k":
            where.append("l.budget_rub_estimate >= 150000")
        if f.budget_min_rub is not None:
            where.append("l.budget_rub_estimate IS NOT NULL AND l.budget_rub_estimate >= ?")
            params.append(float(f.budget_min_rub))
        if f.budget_max_rub is not None:
            where.append("l.budget_rub_estimate IS NOT NULL AND l.budget_rub_estimate <= ?")
            params.append(float(f.budget_max_rub))

        # Direct contact is already hard-enforced above (main lists only).

        if f.min_score is not None:
            where.append("l.score >= ?")
            params.append(float(f.min_score))
        if f.max_score is not None:
            where.append("l.score <= ?")
            params.append(float(f.max_score))
        if f.min_commercial_probability and f.min_commercial_probability > 0:
            where.append("l.intent_score >= ?")
            params.append(float(f.min_commercial_probability))
        if f.min_fit is not None:
            where.append("l.feasibility_score >= ?")
            params.append(float(f.min_fit))

        contact_map = {
            "direct_any": "l.contact_status IN ('direct', 'email', 'form')",
            "direct": "l.contact_status = 'direct'",
            "email": "l.contact_status = 'email'",
            "form": "l.contact_status = 'form'",
            "reply": "l.contact_status = 'reply'",
            "none": "l.contact_status = 'not_found'",
        }
        if f.contact in contact_map:
            where.append(contact_map[f.contact])

        date_col = "l.discovered_at" if f.date_field == "discovered" else "COALESCE(p.published_at, l.discovered_at)"
        effective_days = f.days if f.days is not None else f.fresh_days
        if effective_days is not None and effective_days > 0:
            cutoff = to_iso(utcnow() - timedelta(days=int(effective_days)))
            where.append(f"{date_col} IS NOT NULL AND {date_col} >= ?")
            params.append(cutoff)
        if f.older_than_days is not None and f.older_than_days >= 0:
            old_cutoff = to_iso(utcnow() - timedelta(days=int(f.older_than_days)))
            where.append(f"{date_col} IS NOT NULL AND {date_col} < ?")
            params.append(old_cutoff)
        if f.date_from is not None:
            where.append(f"{date_col} IS NOT NULL AND {date_col} >= ?")
            params.append(to_iso(f.date_from))
        if f.date_to is not None:
            where.append(f"{date_col} IS NOT NULL AND {date_col} <= ?")
            params.append(to_iso(f.date_to))

        for term in self._query_terms(f.query)[:12]:
            pattern = f"%{self._escape_like(term)}%"
            where.append(
                "(p.title LIKE ? ESCAPE '\\' OR p.body LIKE ? ESCAPE '\\' OR "
                "COALESCE(p.author_name, '') LIKE ? ESCAPE '\\' OR COALESCE(p.author_username, '') LIKE ? ESCAPE '\\' OR "
                "COALESCE(p.community, '') LIKE ? ESCAPE '\\' OR COALESCE(l.task_summary, '') LIKE ? ESCAPE '\\')"
            )
            params.extend([pattern] * 6)

        orders = {
            "score": "l.score DESC, l.discovered_at DESC",
            "date": "l.discovered_at DESC, l.score DESC",
            "published": "COALESCE(p.published_at, l.discovered_at) DESC, l.score DESC",
            # Budgets are never converted across currencies: RUB first, then USD, each by amount.
            "budget": (
                "CASE WHEN l.budget_stated = 1 AND UPPER(COALESCE(l.budget_currency, '')) = 'RUB' THEN 0 "
                "WHEN l.budget_stated = 1 AND UPPER(COALESCE(l.budget_currency, '')) = 'USD' THEN 1 ELSE 2 END, "
                "COALESCE(l.budget_max, l.budget_min) DESC, l.score DESC"
            ),
            "contact": (
                "CASE l.contact_status WHEN 'direct' THEN 0 WHEN 'email' THEN 1 WHEN 'form' THEN 2 "
                "WHEN 'reply' THEN 3 ELSE 4 END, l.score DESC"
            ),
            "intent": "l.intent_score DESC, l.score DESC",
        }
        return self._fetch_cards(
            " AND ".join(where),
            params,
            order_by=orders.get(f.sort, orders["score"]),
            limit=f.limit,
            offset=f.offset,
        )

    def filter_options(self) -> dict[str, list[dict[str, str]]]:
        """Distinct values for filter dropdowns: only valid main-source RU/EN direct leads."""
        main = set(main_source_keys())
        with self.connect() as conn:
            valid = (
                "l.status != 'excluded' AND l.direct_contact = 1 "
                "AND l.is_commercial = 1 AND COALESCE(NULLIF(l.language, ''), 'other') IN ('ru', 'en') "
                "AND (l.budget_stated = 0 OR UPPER(COALESCE(l.budget_currency, '')) IN ('RUB', 'USD')) "
                "AND COALESCE(l.lead_type, '') != 'vacancy'"
            )
            params = sorted(main)
            base = (
                f"FROM leads l JOIN posts p ON p.id = l.post_id WHERE {valid} "
                f"AND p.source IN ({','.join('?' for _ in main)})"
            )
            sources = [
                dict(r) for r in conn.execute(
                    f"SELECT DISTINCT p.source AS value, p.source_label AS label {base} ORDER BY p.source_label",
                    params,
                ).fetchall()
            ]
            countries = conn.execute(
                f"SELECT DISTINCT COALESCE(NULLIF(l.country, ''), 'unknown') AS value {base} ORDER BY value",
                params,
            ).fetchall()
            services = conn.execute(
                f"SELECT DISTINCT l.service_category AS value, l.service_label AS label {base} ORDER BY l.service_label",
                params,
            ).fetchall()
            types = conn.execute(f"SELECT DISTINCT l.lead_type AS value {base} ORDER BY l.lead_type", params).fetchall()
        return {
            "sources": sources,
            "countries": [{"value": r["value"], "label": r["value"]} for r in countries],
            "services": [{"value": r["value"], "label": r["label"] or r["value"]} for r in services],
            "lead_types": [{"value": r["value"], "label": r["value"]} for r in types],
        }

    def source_stats(self) -> dict[str, dict[str, Any]]:
        """Per-source counters for the Diagnostics page and final reports."""
        with self.connect() as conn:
            states = {r["source"]: dict(r) for r in conn.execute("SELECT * FROM source_state").fetchall()}
            success_rows = conn.execute(
                """SELECT source, MAX(finished_at) AS last_success_at FROM source_runs
                   WHERE status IN ('ok', 'partial') GROUP BY source"""
            ).fetchall()
            successes = {r["source"]: r["last_success_at"] for r in success_rows}
            valid_lead = (
                "l.status != 'excluded' AND COALESCE(NULLIF(l.language, ''), 'other') IN ('ru', 'en') "
                "AND (l.budget_stated = 0 OR UPPER(COALESCE(l.budget_currency, '')) IN ('RUB', 'USD')) "
                "AND COALESCE(l.lead_type, '') != 'vacancy'"
            )
            order_valid = f"l.is_commercial = 1 AND l.lead_type = 'order' AND {valid_lead}"
            rows = conn.execute(
                f"""SELECT p.source AS source, p.source_label AS label,
                          COUNT(*) AS posts,
                          MAX(p.fetched_at) AS last_fetched_at,
                          COUNT(DISTINCT substr(COALESCE(p.published_at, p.fetched_at), 1, 10)) AS active_days,
                          SUM(CASE WHEN {order_valid} THEN 1 ELSE 0 END) AS orders,
                          SUM(CASE WHEN {order_valid} AND l.direct_contact = 1 THEN 1 ELSE 0 END) AS orders_direct,
                          SUM(CASE WHEN {order_valid} AND l.direct_contact = 1 THEN 1 ELSE 0 END) AS suitable,
                          SUM(CASE WHEN {valid_lead} AND l.status = 'hidden' THEN 1 ELSE 0 END) AS hidden
                   FROM posts p LEFT JOIN leads l ON l.post_id = p.id
                   GROUP BY p.source, p.source_label"""
            ).fetchall()
        main = set(main_source_keys())
        stats: dict[str, dict[str, Any]] = {}
        for row in rows:
            if row["source"] not in main:
                continue
            data = dict(row)
            source = data.pop("source")
            data["posts"] = int(data.get("posts") or 0)
            data["orders"] = int(data.get("orders") or 0)
            data["orders_direct"] = int(data.get("orders_direct") or 0)
            data["suitable"] = int(data.get("suitable") or 0)
            data["hidden"] = int(data.get("hidden") or 0)
            state = states.get(source, {})
            data.update({
                "last_run_at": state.get("last_run_at"),
                "last_success_at": successes.get(source),
                "last_status": state.get("last_status"),
                "last_error": state.get("last_error"),
                "last_message": state.get("last_message"),
                "last_fetched": int(state.get("last_fetched") or 0),
                "last_new_posts": int(state.get("last_new_posts") or 0),
                "last_new_leads": int(state.get("last_new_leads") or 0),
            })
            stats[source] = data
        for source, state in states.items():
            if source not in main or source in stats:
                continue
            stats[source] = {
                "label": source, "posts": 0, "orders": 0, "orders_direct": 0, "suitable": 0, "hidden": 0,
                "last_fetched_at": None, "active_days": 0,
                "last_run_at": state.get("last_run_at"), "last_success_at": successes.get(source),
                "last_status": state.get("last_status"),
                "last_error": state.get("last_error"), "last_message": state.get("last_message"),
                "last_fetched": int(state.get("last_fetched") or 0),
                "last_new_posts": int(state.get("last_new_posts") or 0),
                "last_new_leads": int(state.get("last_new_leads") or 0),
            }
        return stats

    def get_lead(self, lead_id: int) -> LeadCard | None:
        items = self._fetch_cards("l.id = ?", [lead_id], limit=1)
        return items[0] if items else None

    def view_counts(self, *, min_show: float = 20.0, best_min: float = 60.0) -> dict[str, int]:
        views = [
            "new", "best", "best_direct", "today", "all", "all_leads", "telegram", "telegram_budget",
            "other", "budget", "budget_rub", "budget_usd", "no_budget", "ru", "en", "no_contact", "old",
            "urgent", "replies", "favorites", "archive", "hidden", "commercial", "processed", "noncommercial",
        ]
        counts: dict[str, int] = {}
        with self.connect() as conn:
            for view in views:
                where, params = self._view_where(view, min_show=min_show, best_min=best_min)
                sql = f"""SELECT COUNT(*) AS c FROM leads l
                          JOIN posts p ON p.id = l.post_id
                          LEFT JOIN replies r ON r.lead_id = l.id
                          WHERE {where}"""
                counts[view] = int(conn.execute(sql, params).fetchone()["c"])
        return counts

    def count_events(self) -> int:
        with self.connect() as conn:
            return int(conn.execute("SELECT COUNT(*) AS c FROM events").fetchone()["c"])

    def rescore_leads(self, adjust_fn: Any) -> list[tuple[int, float, float]]:
        """Recompute score = base + feedback adjustment - penalty for all leads.

        Used by the local feedback learner so ranking changes immediately after
        feedback, not only for future publications. Returns (lead_id, old, new).
        """
        cards = self._fetch_cards("1=1")
        changes: list[tuple[int, float, float]] = []
        now = to_iso(utcnow())
        with self.transaction() as conn:
            for card in cards:
                adjustment = round(float(adjust_fn(card)), 2)
                breakdown = parse_json_dict(card.score_breakdown)
                penalty = float(breakdown.get("penalty", 0.0) or 0.0)
                raw_total = card.base_score + adjustment - penalty
                total = max(0.0, min(100.0, raw_total))
                if not card.is_commercial:
                    total = min(total, 35.0)
                total = round(total, 2)
                if abs(total - card.score) < 0.005 and abs(adjustment - card.feedback_adjustment) < 0.005:
                    continue
                breakdown["feedback_adjustment"] = adjustment
                breakdown["total"] = total
                conn.execute(
                    """UPDATE leads SET score = ?, feedback_adjustment = ?, score_breakdown_json = ?,
                              updated_at = ? WHERE id = ?""",
                    (
                        total,
                        adjustment,
                        json.dumps(breakdown, ensure_ascii=False),
                        now,
                        card.id,
                    ),
                )
                changes.append((card.id, card.score, total))
        return changes

    def set_status(self, lead_id: int, status: str | LeadStatus) -> None:
        new_status = status.value if isinstance(status, LeadStatus) else LeadStatus(str(status)).value
        now = to_iso(utcnow())
        with self.transaction() as conn:
            if new_status == LeadStatus.PROCESSED.value:
                conn.execute(
                    """UPDATE leads SET status = ?, processed_at = COALESCE(processed_at, ?),
                              archived_at = NULL, updated_at = ? WHERE id = ?""",
                    (new_status, now, now, lead_id),
                )
            elif new_status == LeadStatus.ARCHIVED.value:
                conn.execute(
                    """UPDATE leads SET status = ?, archived_at = ?, updated_at = ? WHERE id = ?""",
                    (new_status, now, now, lead_id),
                )
            elif new_status == LeadStatus.HIDDEN.value:
                conn.execute(
                    """UPDATE leads SET status = ?, archived_at = NULL, updated_at = ? WHERE id = ?""",
                    (new_status, now, lead_id),
                )
            else:
                conn.execute(
                    """UPDATE leads SET status = ?, processed_at = NULL, archived_at = NULL,
                              updated_at = ? WHERE id = ?""",
                    (new_status, now, lead_id),
                )

    def toggle_favorite(self, lead_id: int) -> bool:
        now = to_iso(utcnow())
        with self.transaction() as conn:
            row = conn.execute("SELECT is_favorite FROM leads WHERE id = ?", (lead_id,)).fetchone()
            if not row:
                raise KeyError(lead_id)
            value = 0 if row["is_favorite"] else 1
            conn.execute(
                "UPDATE leads SET is_favorite = ?, updated_at = ? WHERE id = ?",
                (value, now, lead_id),
            )
            return bool(value)

    # ------------------------------------------------------------ settings
    def get_setting(self, key: str, default: str | None = None) -> str | None:
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
            return row["value"] if row else default

    def set_setting(self, key: str, value: Any) -> None:
        now = to_iso(utcnow())
        with self.transaction() as conn:
            conn.execute(
                """INSERT INTO settings (key, value, updated_at) VALUES (?, ?, ?)
                   ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at""",
                (key, str(value), now),
            )

    def get_all_settings(self) -> dict[str, str]:
        with self.connect() as conn:
            rows = conn.execute("SELECT key, value FROM settings").fetchall()
            return {r["key"]: r["value"] for r in rows}

    # ---------------------------------------------------------- source runs
    def record_source_run(
        self,
        *,
        source: str,
        started_at: Any,
        finished_at: Any,
        status: str,
        fetched: int = 0,
        new_posts: int = 0,
        new_leads: int = 0,
        duplicates: int = 0,
        errors: int = 0,
        message: str = "",
        duration_ms: int = 0,
    ) -> int:
        now = to_iso(utcnow())
        with self.transaction() as conn:
            cur = conn.execute(
                """INSERT INTO source_runs (
                       source, started_at, finished_at, status, fetched, new_posts,
                       new_leads, duplicates, errors, message, duration_ms
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    source, to_iso(started_at), to_iso(finished_at), status, fetched,
                    new_posts, new_leads, duplicates, errors, truncate(message, 1000), duration_ms,
                ),
            )
            conn.execute(
                """INSERT INTO source_state (
                       source, last_run_at, last_status, last_error, last_fetched,
                       last_new_posts, last_new_leads, last_duplicates, last_duration_ms,
                       last_message, updated_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(source) DO UPDATE SET
                       last_run_at = excluded.last_run_at,
                       last_status = excluded.last_status,
                       last_error = excluded.last_error,
                       last_fetched = excluded.last_fetched,
                       last_new_posts = excluded.last_new_posts,
                       last_new_leads = excluded.last_new_leads,
                       last_duplicates = excluded.last_duplicates,
                       last_duration_ms = excluded.last_duration_ms,
                       last_message = excluded.last_message,
                       updated_at = excluded.updated_at""",
                (
                    source, to_iso(finished_at), status, message if status in {"unavailable", "error", "partial"} else None,
                    fetched, new_posts, new_leads, duplicates, duration_ms, truncate(message, 1000), now,
                ),
            )
            return int(cur.lastrowid)

    def source_states(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM source_state ORDER BY source").fetchall()
            return [dict(r) for r in rows]

    def recent_runs(self, limit: int = 25) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM source_runs ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------- notifications
    def leads_for_notification(
        self,
        min_score: float,
        limit: int = 5,
        *,
        sources: list[str] | None = None,
        services: list[str] | None = None,
        lead_types: list[str] | None = None,
    ) -> list[LeadCard]:
        # v4: notifications only for fresh (7 days) direct orders in RU/EN with RUB/USD/no budget.
        excluded = excluded_source_keys()
        src_clause = ""
        params: list[Any] = []
        if excluded:
            src_clause = f" AND p.source NOT IN ({','.join('?' for _ in excluded)})"
        where = (
            "(l.is_commercial = 1 AND l.lead_type = 'order'"
            " AND l.status NOT IN ('archived', 'hidden', 'excluded') AND l.notified_at IS NULL"
            " AND l.lead_type = 'order'"
            " AND l.direct_contact = 1"
            " AND COALESCE(NULLIF(l.language, ''), 'other') IN ('ru', 'en')"
            " AND (l.budget_stated = 0 OR UPPER(COALESCE(l.budget_currency, '')) IN ('RUB', 'USD'))"
            f" AND COALESCE(p.published_at, l.discovered_at) >= ?"
            f" AND l.score >= ? AND l.feasibility_score >= 0.45){src_clause}"
        )
        # Placeholders are positional: the two scalar params come before the NOT IN list.
        params.append(to_iso(utcnow() - timedelta(days=7)))
        params.append(min_score)
        if excluded:
            params.extend(excluded)
        if sources:
            where += " AND p.source IN (" + ",".join("?" for _ in sources) + ")"
            params.extend(sources)
        if services:
            where += " AND l.service_category IN (" + ",".join("?" for _ in services) + ")"
            params.extend(services)
        if lead_types:
            where += " AND l.lead_type IN (" + ",".join("?" for _ in lead_types) + ")"
            params.extend(lead_types)
        return self._fetch_cards(
            where, params, order_by="l.score DESC, l.discovered_at DESC", limit=limit
        )

    def mark_notified(self, lead_ids: list[int], chat_id: str) -> None:
        if not lead_ids:
            return
        now = to_iso(utcnow())
        with self.transaction() as conn:
            for lead_id in lead_ids:
                conn.execute(
                    "UPDATE leads SET notified_at = ?, updated_at = ? WHERE id = ?",
                    (now, now, lead_id),
                )
                conn.execute(
                    "INSERT INTO notifications (lead_id, chat_id, status, sent_at) VALUES (?, ?, 'sent', ?)",
                    (lead_id, str(chat_id), now),
                )

    def record_notification(self, lead_id: int | None, chat_id: str | None, status: str, error: str | None = None) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO notifications (lead_id, chat_id, status, error, sent_at) VALUES (?, ?, ?, ?, ?)",
                (lead_id, str(chat_id) if chat_id else None, status, truncate(error or "", 500) if error else None, to_iso(utcnow())),
            )

    def recent_notifications(self, limit: int = 10) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM notifications ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]

    # --------------------------------------------------------------- events
    def add_event(
        self,
        kind: str,
        message: str,
        *,
        level: str = "info",
        lead_id: int | None = None,
        meta: dict[str, Any] | None = None,
    ) -> int:
        with self.transaction() as conn:
            cur = conn.execute(
                "INSERT INTO events (kind, level, lead_id, message, meta_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    kind, level if level in {"info", "warning", "error"} else "info", lead_id,
                    truncate(str(message or ""), 2000), json.dumps(meta or {}, ensure_ascii=False, default=str),
                    to_iso(utcnow()),
                ),
            )
            return int(cur.lastrowid)

    def list_events(
        self,
        limit: int = 100,
        *,
        level: str | None = None,
        errors_only: bool = False,
        kinds: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        where = ["1=1"]
        params: list[Any] = []
        if errors_only:
            where.append("e.level IN ('error', 'warning')")
        elif level:
            where.append("e.level = ?")
            params.append(level)
        if kinds:
            where.append("e.kind IN (" + ",".join("?" for _ in kinds) + ")")
            params.extend(kinds)
        sql = f"""SELECT e.*, p.title AS lead_title, p.url AS lead_url
                  FROM events e
                  LEFT JOIN leads l ON l.id = e.lead_id
                  LEFT JOIN posts p ON p.id = l.post_id
                  WHERE {' AND '.join(where)}
                  ORDER BY e.id DESC LIMIT ?"""
        params.append(int(limit))
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            result = []
            for r in rows:
                item = dict(r)
                item["meta"] = parse_json_dict(item.pop("meta_json", "{}"))
                result.append(item)
            return result

    def clear_error_log(self) -> int:
        with self.transaction() as conn:
            cur = conn.execute("DELETE FROM events WHERE level IN ('error', 'warning')")
            return int(cur.rowcount or 0)

    # --------------------------------------------------- database management
    def backups_dir(self) -> Path:
        path = self.path.parent / "backups"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def integrity_check(self) -> dict[str, Any]:
        messages: list[str] = []
        fk_issues: list[dict[str, Any]] = []
        try:
            with self.connect() as conn:
                rows = conn.execute("PRAGMA integrity_check").fetchall()
                messages = [str(r[0]) for r in rows]
                fk_rows = conn.execute("PRAGMA foreign_key_check").fetchall()
                fk_issues = [dict(r) for r in fk_rows]
        except sqlite3.DatabaseError as exc:
            messages = [f"SQLite error: {exc}"]
        ok = messages == ["ok"] and not fk_issues
        return {"ok": ok, "messages": messages, "foreign_key_issues": fk_issues}

    def backup(self, destination: str | Path | None = None) -> Path:
        """Create a consistent SQLite backup using the online backup API."""
        if destination is None:
            stamp = utcnow().strftime("%Y%m%d_%H%M%S")
            destination = self.backups_dir() / f"bidloom_backup_{stamp}.db"
        dest_path = Path(destination)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as src:
            dest = sqlite3.connect(dest_path)
            try:
                src.backup(dest)
                dest.execute("PRAGMA journal_mode = DELETE")
                dest.commit()
            finally:
                dest.close()
        return dest_path

    def list_backups(self) -> list[dict[str, Any]]:
        folder = self.path.parent / "backups"
        if not folder.exists():
            return []
        items = []
        for path in sorted(folder.glob("*.db"), key=lambda p: p.stat().st_mtime, reverse=True):
            stat = path.stat()
            items.append({
                "name": path.name, "path": str(path), "size": stat.st_size,
                "created_at": datetime.fromtimestamp(stat.st_mtime, tz=UTC),
            })
        return items

    @staticmethod
    def _validate_backup_file(path: Path) -> dict[str, Any]:
        if not path.exists() or path.stat().st_size == 0:
            raise ValueError("Файл резервной копии не найден или пуст.")
        try:
            conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
            try:
                conn.row_factory = sqlite3.Row
                integrity = [r[0] for r in conn.execute("PRAGMA integrity_check").fetchall()]
                if integrity != ["ok"]:
                    raise ValueError("Резервная копия повреждена: " + "; ".join(map(str, integrity))[:300])
                tables = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                required = {"posts", "leads", "replies", "settings"}
                missing = required - tables
                if missing:
                    raise ValueError("В файле нет обязательных таблиц Bidloom: " + ", ".join(sorted(missing)))
                return {"tables": sorted(tables), "posts": conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0], "leads": conn.execute("SELECT COUNT(*) FROM leads").fetchone()[0]}
            finally:
                conn.close()
        except sqlite3.DatabaseError as exc:
            raise ValueError(f"Не удалось открыть файл как базу SQLite: {exc}") from exc

    def restore_backup(self, source_path: str | Path) -> dict[str, Any]:
        """Validate and restore a backup via SQLite backup API. Auto-backup first."""
        source_path = Path(source_path)
        info = self._validate_backup_file(source_path)
        safety = self.backup(self.backups_dir() / f"pre_restore_{utcnow().strftime('%Y%m%d_%H%M%S')}.db")
        src = sqlite3.connect(source_path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            with self.connect() as dst:
                src.backup(dst)
                dst.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            src.close()
        self.init_schema()
        return {"restored_from": str(source_path), "safety_backup": str(safety), **info}

    def vacuum(self) -> None:
        with self.connect() as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            conn.execute("VACUUM")

    def clear_history(self) -> dict[str, int]:
        """Clear operation/search history only; leads, replies, feedback and settings stay."""
        with self.transaction() as conn:
            counts = {
                "events": int(conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]),
                "source_runs": int(conn.execute("SELECT COUNT(*) FROM source_runs").fetchone()[0]),
                "notifications": int(conn.execute("SELECT COUNT(*) FROM notifications").fetchone()[0]),
            }
            conn.execute("DELETE FROM events")
            conn.execute("DELETE FROM source_runs")
            conn.execute("DELETE FROM notifications")
        self.add_event("maintenance", "История операций, запусков и уведомлений очищена.", level="info", meta=counts)
        return counts

    def delete_archived_leads(self) -> int:
        with self.transaction() as conn:
            cur = conn.execute("DELETE FROM posts WHERE id IN (SELECT post_id FROM leads WHERE status = 'archived')")
            return int(cur.rowcount or 0)

    def delete_all_leads(self) -> int:
        """Delete all publications/leads/replies/feedback. Settings and learned stats stay."""
        with self.transaction() as conn:
            cur = conn.execute("DELETE FROM posts")
            return int(cur.rowcount or 0)

    def reset_all_data(self, *, keep_settings: bool = True) -> Path:
        """Backup first, then wipe all data (optionally settings too)."""
        backup_path = self.backup(self.backups_dir() / f"pre_reset_{utcnow().strftime('%Y%m%d_%H%M%S')}.db")
        with self.transaction() as conn:
            for table in ("posts", "notifications", "source_runs", "source_state", "events", "feature_stats"):
                conn.execute(f"DELETE FROM {table}")
            conn.execute("DELETE FROM replies")
            if not keep_settings:
                conn.execute("DELETE FROM settings")
            try:
                conn.execute("DELETE FROM sqlite_sequence")
            except sqlite3.OperationalError:
                pass
        self.vacuum()
        self.add_event("maintenance", f"База данных очищена. Резервная копия: {backup_path.name}", level="warning")
        return backup_path
