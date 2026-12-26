"""Telegram notifications via Bot API. Sends only a digest of top new leads."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from .config import Settings
from .db import Database
from .models import CONTACT_STATUS_LABELS, LeadCard
from .sources.base import SourceHTTPError, http_request
from .utils import format_budget, from_iso, parse_json_list, to_iso, truncate, utcnow

logger = logging.getLogger(__name__)

MAX_MESSAGE_LENGTH = 3900

KEY_NOTIFY_ENABLED = "notify.enabled"
KEY_NOTIFY_MIN_SCORE = "notify.min_score"
KEY_NOTIFY_TOP_N = "notify.top_n"
KEY_NOTIFY_SOURCES = "notify.sources"
KEY_NOTIFY_SERVICES = "notify.services"
KEY_NOTIFY_FREQUENCY = "notify.frequency_minutes"
KEY_NOTIFY_LAST_SENT = "notify.last_sent_at"


def _as_bool(value: Any, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on", "да"}


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [str(v) for v in parsed if str(v).strip()]
        except ValueError:
            return [v.strip() for v in value.split(",") if v.strip()]
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(v) for v in value if str(v).strip()]
    return []


def get_notify_config(repo: Database, settings: Settings) -> dict[str, Any]:
    """Persistent notification settings (settings table) with env fallbacks."""
    try:
        enabled = _as_bool(repo.get_setting(KEY_NOTIFY_ENABLED), True)
        min_score = float(repo.get_setting(KEY_NOTIFY_MIN_SCORE, settings.min_score_to_notify) or settings.min_score_to_notify)
        top_n = int(float(repo.get_setting(KEY_NOTIFY_TOP_N, settings.notify_top_n) or settings.notify_top_n))
        frequency = int(float(repo.get_setting(KEY_NOTIFY_FREQUENCY, 0) or 0))
        sources = _as_list(repo.get_setting(KEY_NOTIFY_SOURCES))
        services = _as_list(repo.get_setting(KEY_NOTIFY_SERVICES))
        last_sent = from_iso(repo.get_setting(KEY_NOTIFY_LAST_SENT))
    except (TypeError, ValueError):
        enabled, min_score, top_n, frequency, sources, services, last_sent = True, float(settings.min_score_to_notify), int(settings.notify_top_n), 0, [], [], None
    return {
        "enabled": enabled,
        "min_score": max(0.0, min(100.0, min_score)),
        "top_n": max(1, min(20, top_n)),
        "frequency_minutes": max(0, min(7 * 24 * 60, frequency)),
        "sources": sources,
        "services": services,
        "last_sent_at": last_sent,
    }


def save_notify_config(
    repo: Database,
    *,
    enabled: bool,
    min_score: float,
    top_n: int,
    frequency_minutes: int,
    sources: list[str],
    services: list[str],
) -> dict[str, Any]:
    repo.set_setting(KEY_NOTIFY_ENABLED, "true" if enabled else "false")
    repo.set_setting(KEY_NOTIFY_MIN_SCORE, str(max(0.0, min(100.0, float(min_score)))))
    repo.set_setting(KEY_NOTIFY_TOP_N, str(max(1, min(20, int(top_n)))))
    repo.set_setting(KEY_NOTIFY_FREQUENCY, str(max(0, min(7 * 24 * 60, int(frequency_minutes)))))
    repo.set_setting(KEY_NOTIFY_SOURCES, json.dumps([str(s) for s in sources], ensure_ascii=False))
    repo.set_setting(KEY_NOTIFY_SERVICES, json.dumps([str(s) for s in services], ensure_ascii=False))
    return {
        "enabled": bool(enabled), "min_score": float(min_score), "top_n": int(top_n),
        "frequency_minutes": int(frequency_minutes), "sources": list(sources), "services": list(services),
    }


@dataclass
class NotifyResult:
    status: str = "skipped"  # sent | empty | skipped | failed
    sent_lead_ids: list[int] = field(default_factory=list)
    error: str | None = None
    message: str = ""

    @property
    def sent_count(self) -> int:
        return len(self.sent_lead_ids)


class TelegramNotifier:
    def __init__(self, settings: Settings, repo: Database):
        self.settings = settings
        self.repo = repo

    @property
    def configured(self) -> bool:
        return self.settings.notify_configured

    def format_lead(self, index: int, card: LeadCard) -> str:
        lines = [
            f"{index}. [{card.score:.0f}/100] {card.source_label} · {card.recommended_service or card.service_label}",
            truncate(card.task_summary or card.title or card.body, 220),
        ]
        meta: list[str] = []
        if card.budget_stated and (card.budget_min is not None or card.budget_max is not None):
            meta.append("Бюджет: " + format_budget(card.budget_min, card.budget_max, card.budget_currency))
        if card.urgency == "high":
            meta.append("Срочно")
        status_label = CONTACT_STATUS_LABELS.get(card.contact_status, "")
        if status_label:
            meta.append("Связь: " + status_label)
        if card.contact.primary_method:
            meta.append(truncate(card.contact.primary_method, 80))
        if meta:
            lines.append(" | ".join(meta))
        lines.append(card.url)
        return "\n".join(lines)

    def build_digest(self, leads: list[LeadCard]) -> tuple[str, list[LeadCard]]:
        header = "🔥 <b>Bidloom</b> — лучшие новые заказы\n\n"
        # Plain text is used for sending (no parse_mode), so strip the tag.
        header = header.replace("<b>", "").replace("</b>", "")
        footer = "\n\nЧерновики ответов ждут в панели. Отправка сообщений — только вручную."
        included: list[LeadCard] = []
        blocks: list[str] = []
        for index, card in enumerate(leads, start=1):
            block = self.format_lead(index, card)
            candidate = header + "\n\n".join(blocks + [block]) + footer
            if len(candidate) > MAX_MESSAGE_LENGTH:
                break
            blocks.append(block)
            included.append(card)
        return header + "\n\n".join(blocks) + footer, included

    def send_text(self, text: str) -> tuple[bool, str | None]:
        if not self.configured:
            return False, "Уведомления не настроены (TELEGRAM_NOTIFY_BOT_TOKEN / TELEGRAM_NOTIFY_CHAT_ID)."
        token = self.settings.telegram_notify_bot_token.strip()
        chat_id = self.settings.telegram_notify_chat_id.strip()
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        try:
            response = http_request(
                "POST",
                url,
                json_body={
                    "chat_id": chat_id,
                    "text": truncate(text, MAX_MESSAGE_LENGTH, suffix="…"),
                    "disable_web_page_preview": True,
                },
                timeout=20.0,
                retries=2,
            )
            data: dict[str, Any] = response.json()
            if not data.get("ok"):
                return False, truncate(str(data.get("description") or "Telegram Bot API вернул ошибку."), 300)
            return True, None
        except SourceHTTPError as exc:
            return False, str(exc)
        except ValueError:
            return False, "Telegram Bot API вернул некорректный ответ."
        except Exception as exc:  # never leak the token
            return False, f"Ошибка отправки уведомления: {type(exc).__name__}"

    def notify_new_leads(
        self,
        *,
        min_score: float | None = None,
        top_n: int | None = None,
        ignore_frequency: bool = False,
    ) -> NotifyResult:
        cfg = get_notify_config(self.repo, self.settings)
        if not cfg["enabled"]:
            return NotifyResult(status="skipped", error="Уведомления отключены в настройках.")
        if not self.configured:
            return NotifyResult(status="skipped", error="Уведомления в Telegram не настроены (TELEGRAM_NOTIFY_BOT_TOKEN / TELEGRAM_NOTIFY_CHAT_ID).")
        now = utcnow()
        if not ignore_frequency and cfg["frequency_minutes"] > 0 and cfg["last_sent_at"] is not None:
            elapsed = now - cfg["last_sent_at"]
            if elapsed < timedelta(minutes=cfg["frequency_minutes"]):
                return NotifyResult(
                    status="skipped",
                    message=f"Следующий дайджест не раньше чем через {cfg['frequency_minutes']} мин. после предыдущего.",
                )
        threshold = float(cfg["min_score"] if min_score is None else min_score)
        limit = max(1, int(cfg["top_n"] if top_n is None else top_n))
        leads = self.repo.leads_for_notification(
            threshold, limit=limit,
            sources=cfg["sources"] or None,
            services=cfg["services"] or None,
            lead_types=["order"],
        )
        if not leads:
            return NotifyResult(status="empty", message="Нет новых заказов выше порога уведомлений.")
        text, included = self.build_digest(leads)
        if not included:
            return NotifyResult(status="empty", message="Не удалось собрать дайджест.")
        ok, error = self.send_text(text)
        chat_id = self.settings.telegram_notify_chat_id.strip()
        if ok:
            ids = [c.id for c in included]
            self.repo.mark_notified(ids, chat_id)
            self.repo.set_setting(KEY_NOTIFY_LAST_SENT, to_iso(now))
            logger.info("Telegram digest sent: %s leads", len(ids))
            return NotifyResult(status="sent", sent_lead_ids=ids, message=f"Отправлен дайджест по {len(ids)} заказам.")
        self.repo.record_notification(None, chat_id, "failed", error)
        logger.warning("Telegram notification failed: %s", error)
        return NotifyResult(status="failed", error=error)

    def send_test(self) -> tuple[bool, str | None]:
        return self.send_text("Bidloom: тестовое уведомление. Канал уведомлений работает.")
