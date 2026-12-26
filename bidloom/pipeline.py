"""Collection pipeline: fetch -> dedupe/update -> analyze -> score -> drafts -> notify."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Callable

from .ai.analyzer import HybridAnalyzer
from .ai.contacts import extract_contacts
from .ai.feedback import FeedbackLearner
from .ai.reply_generator import ReplyGenerator
from .ai.scorer import score_lead
from .config import Settings, apply_db_overrides
from .db import Database
from .models import FetchResult, LeadCard, LeadType, RawPost, ReplyStyle
from .notifier import NotifyResult, TelegramNotifier
from .services import prepare_reply_variants
from .source_policy import is_main_source
from .sources.base import SourceAdapter
from .sources.registry import build_enabled_adapters
from .utils import is_supported_currency, to_iso, truncate, utcnow

logger = logging.getLogger(__name__)

STRONG_LEAD_SCORE = 75.0


@dataclass
class SourceRunSummary:
    source: str
    label: str
    status: str
    fetched: int = 0
    new_posts: int = 0
    updated_posts: int = 0
    new_leads: int = 0
    duplicates: int = 0
    errors: int = 0
    duration_ms: int = 0
    message: str = ""


@dataclass
class RunReport:
    started_at: datetime
    finished_at: datetime | None = None
    duration_ms: int = 0
    source_results: list[SourceRunSummary] = field(default_factory=list)
    fetched: int = 0
    new_posts: int = 0
    updated_posts: int = 0
    duplicates: int = 0
    analyzed: int = 0
    commercial_leads: int = 0
    high_score_leads: int = 0
    drafts_created: int = 0
    errors: int = 0
    cancelled: bool = False
    notification_status: str = "skipped"
    notifications_sent: int = 0
    notification_error: str | None = None
    top_leads: list[dict[str, Any]] = field(default_factory=list)
    llm_calls: int = 0
    llm_fallbacks: int = 0
    llm_last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["started_at"] = to_iso(self.started_at)
        data["finished_at"] = to_iso(self.finished_at)
        return data

    def summary_text(self) -> str:
        ok_sources = sum(1 for r in self.source_results if r.status in {"ok", "partial"} and (r.new_posts > 0 or r.updated_posts > 0))
        lines = [
            f"Источников обработано: {len(self.source_results)} (с новыми/обновлёнными публикациями: {ok_sources})",
            f"Получено публикаций: {self.fetched}; новых: {self.new_posts}; обновлено: {self.updated_posts}; дубликатов: {self.duplicates}",
            f"Проанализировано: {self.analyzed}; коммерческих заказов: {self.commercial_leads}; перспективных (≥{STRONG_LEAD_SCORE:.0f}): {self.high_score_leads}",
            f"Заказов с подготовленными ответами: {self.drafts_created}",
            f"Уведомления: {self.notification_status}"
            + (f" ({self.notifications_sent})" if self.notifications_sent else ""),
        ]
        if self.cancelled:
            lines.append("Поиск остановлен пользователем.")
        if self.errors:
            lines.append(f"Ошибок/недоступных источников: {self.errors}")
        if self.llm_calls:
            lines.append(f"Qwen вызовов: {self.llm_calls}, fallback: {self.llm_fallbacks}")
        return "\n".join(lines)


class CollectionPipeline:
    def __init__(
        self,
        settings: Settings,
        repo: Database,
        *,
        adapters: list[SourceAdapter] | None = None,
        analyzer: HybridAnalyzer | None = None,
        reply_generator: ReplyGenerator | None = None,
        learner: FeedbackLearner | None = None,
        notifier: TelegramNotifier | None = None,
    ):
        self.settings = settings
        self.repo = repo
        self._custom_adapters = adapters is not None
        self._custom_analyzer = analyzer is not None
        self._custom_reply_generator = reply_generator is not None
        self._custom_learner = learner is not None
        self._custom_notifier = notifier is not None
        self.adapters = adapters if adapters is not None else build_enabled_adapters(settings, repo=repo)
        self.analyzer = analyzer or HybridAnalyzer(settings)
        self.reply_generator = reply_generator or ReplyGenerator(settings, self.analyzer.client)
        self.learner = learner or FeedbackLearner(
            repo,
            min_samples=settings.feedback_min_feature_samples,
            max_adjustment=settings.feedback_max_adjustment,
            enabled=settings.feedback_learning_enabled,
        )
        self.notifier = notifier or TelegramNotifier(settings, repo)

    # ------------------------------------------------------------- helpers
    def _sync_runtime_settings(self) -> None:
        """Apply DB overrides (AI/thresholds/notifications) before each run."""
        apply_db_overrides(self.settings, self.repo)
        if not self._custom_analyzer:
            self.analyzer.settings = self.settings
            client = getattr(self.analyzer, "client", None)
            if client is not None:
                client.enabled = bool(self.settings.llm_enabled)
                client.base_url = (self.settings.llm_base_url or "").strip().rstrip("/")
                client.model = (self.settings.llm_model or "qwen3:8b").strip()
                client.api_key = (self.settings.llm_api_key or "").strip()
                client.timeout = float(self.settings.llm_timeout)
                client.temperature = float(self.settings.llm_temperature)
            if not self._custom_reply_generator:
                self.reply_generator.settings = self.settings
                self.reply_generator.client = client
        elif not self._custom_reply_generator:
            self.reply_generator.settings = self.settings
        if not self._custom_learner:
            self.learner.min_samples = max(1, int(self.settings.feedback_min_feature_samples))
            self.learner.max_adjustment = float(self.settings.feedback_max_adjustment)
            self.learner.enabled = bool(self.settings.feedback_learning_enabled)
        if not self._custom_notifier:
            self.notifier.settings = self.settings
        if not self._custom_adapters:
            # Config file may have been edited from the settings page.
            self.adapters = build_enabled_adapters(self.settings, repo=self.repo)

    @staticmethod
    def _is_cancelled(cancel_event: Any = None, cancel_check: Callable[[], bool] | None = None) -> bool:
        if cancel_event is not None:
            try:
                if cancel_event.is_set():
                    return True
            except Exception:
                pass
        if cancel_check is not None:
            try:
                return bool(cancel_check())
            except Exception:
                return False
        return False

    def _event(self, kind: str, message: str, *, level: str = "info", lead_id: int | None = None, meta: dict[str, Any] | None = None) -> None:
        try:
            self.repo.add_event(kind, message, level=level, lead_id=lead_id, meta=meta)
        except Exception:
            logger.exception("Could not record event")

    def _mark_telegram_processed(self, post: RawPost, lead_id: int | None = None) -> None:
        """Update the Telegram message ledger so the same message is never ingested twice."""
        raw = post.raw or {}
        try:
            source_id = int(raw.get("telegram_source_id") or 0)
            message_id = int(raw.get("message_id") or 0)
        except (TypeError, ValueError):
            return
        if not source_id or not message_id:
            return
        try:
            from .telegram.store import TelegramSourceStore

            store = TelegramSourceStore(self.repo)
            is_new = store.mark_message(source_id, message_id, matched=True, lead_id=lead_id)
            if is_new:
                store.record_scan(source_id, processed_delta=1, matched_delta=1)
        except Exception:
            logger.exception("Could not update Telegram message ledger")

    # ------------------------------------------------------------------ run
    def run(
        self,
        *,
        source_keys: list[str] | None = None,
        notify: bool = True,
        cancel_event: Any = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> RunReport:
        report = RunReport(started_at=utcnow())
        run_start = time.perf_counter()
        self._sync_runtime_settings()
        if hasattr(self.analyzer, "reset_run_budget"):
            self.analyzer.reset_run_budget()
        llm_reply_budget = max(0, int(self.settings.llm_max_calls_per_run))
        llm_replies_used = 0
        new_lead_ids: list[int] = []
        cancelled = False

        selected = [a for a in self.adapters if source_keys is None or a.key in source_keys]
        for adapter in selected:
            if self._is_cancelled(cancel_event, cancel_check):
                cancelled = True
                break
            started = utcnow()
            t0 = time.perf_counter()
            label = getattr(adapter, "label", adapter.key)
            try:
                result: FetchResult = adapter.fetch_safe()
            except Exception as exc:  # fetch_safe should isolate, but keep pipeline safe
                logger.exception("Adapter %s broke isolation", adapter.key)
                result = FetchResult(source=adapter.key, status="unavailable", error=f"{type(exc).__name__}: {truncate(str(exc), 160)}")

            if result.status == "disabled":
                summary = SourceRunSummary(
                    source=adapter.key, label=label, status="disabled",
                    message=result.error or "Источник отключён",
                )
                report.source_results.append(summary)
                self.repo.record_source_run(
                    source=adapter.key, started_at=started, finished_at=utcnow(), status="disabled",
                    message=summary.message, duration_ms=int((time.perf_counter() - t0) * 1000),
                )
                continue

            fetched = int(result.raw_count or len(result.posts))
            new_posts = 0
            updated_posts = 0
            new_leads = 0
            duplicates = 0
            analysis_errors = 0
            drafts = 0

            if result.status in {"unavailable", "error"} or (not result.posts and result.status not in {"ok", "partial", "skipped"}):
                message = result.error or "; ".join(result.notes) or "Источник недоступен"
                summary = SourceRunSummary(
                    source=adapter.key, label=label, status="unavailable", fetched=fetched,
                    errors=1, duration_ms=int((time.perf_counter() - t0) * 1000), message=message,
                )
                report.source_results.append(summary)
                report.errors += 1
                self.repo.record_source_run(
                    source=adapter.key, started_at=started, finished_at=utcnow(), status="unavailable",
                    fetched=fetched, errors=1, message=message, duration_ms=summary.duration_ms,
                )
                self._event("source", f"{label}: {message}", level="error", meta={"source": adapter.key, "status": "unavailable"})
                continue

            if result.status == "partial" and result.error:
                self._event("source", f"{label}: {result.error}", level="warning", meta={"source": adapter.key, "status": "partial"})

            limit_reached = False
            for post in result.posts:
                if self._is_cancelled(cancel_event, cancel_check):
                    cancelled = True
                    break
                if new_posts >= int(self.settings.max_posts_per_run):
                    limit_reached = True
                    break
                try:
                    post_id, created = self.repo.insert_post(post)
                    refreshed = False
                    if not created:
                        # Same publication may have been edited (new budget/details).
                        refreshed = self.repo.refresh_post_content(post)
                        if refreshed:
                            updated_posts += 1
                            report.updated_posts += 1
                        else:
                            existing = self.repo.get_post(post_id)
                            if not existing or existing.get("processing_status") not in {"error", "pending"}:
                                duplicates += 1
                                self._mark_telegram_processed(post, lead_id=None)
                                continue
                    else:
                        new_posts += 1

                    contact = extract_contacts(post)
                    analysis = self.analyzer.analyze(post, contact)
                    adjustment = self.learner.adjustment_for_post(post, analysis)
                    breakdown = score_lead(post, analysis, contact, adjustment=adjustment)
                    lead_id = self.repo.save_lead(post_id, analysis, breakdown, contact)

                    suitable = bool(
                        analysis.is_commercial_request
                        and analysis.lead_type == LeadType.ORDER
                        and analysis.direct_contact
                        and analysis.language in {"ru", "en"}
                        and (not analysis.budget.stated or is_supported_currency(analysis.budget.currency))
                        and is_main_source(post.source)
                    )
                    if (
                        suitable
                        and breakdown.total >= float(self.settings.min_score_for_reply)
                        and analysis.feasibility_score >= 0.35
                    ):
                        if self._is_cancelled(cancel_event, cancel_check):
                            cancelled = True
                        else:
                            had_reply = self.repo.get_reply(lead_id) is not None
                            existing_variants = self.repo.get_reply_variants(lead_id)
                            if not existing_variants:
                                use_llm = llm_replies_used < llm_reply_budget
                                variants = prepare_reply_variants(
                                    self.repo, self.settings, lead_id, use_llm=use_llm, overwrite=False
                                )
                                if any(v.generator.startswith("qwen") for v in variants):
                                    llm_replies_used += 1
                                if not had_reply and self.repo.get_reply(lead_id) is not None:
                                    drafts += 1

                    self.repo.mark_post_processed(post_id)
                    self._mark_telegram_processed(post, lead_id=lead_id)
                    report.analyzed += 1
                    if analysis.is_commercial_request and analysis.lead_type == LeadType.ORDER:
                        new_leads += 1
                        report.commercial_leads += 1
                        if suitable:
                            new_lead_ids.append(lead_id)
                            if breakdown.total >= STRONG_LEAD_SCORE:
                                report.high_score_leads += 1
                except Exception as exc:
                    analysis_errors += 1
                    logger.exception("Failed to process post %s from %s", post.external_id, adapter.key)
                    self._event(
                        "analysis",
                        f"Ошибка обработки публикации {adapter.key}/{post.external_id}: {type(exc).__name__}: {truncate(str(exc), 240)}",
                        level="error",
                        meta={"source": adapter.key, "external_id": post.external_id, "url": post.url},
                    )
                    try:
                        with self.repo.connect() as conn:
                            conn.execute(
                                "UPDATE posts SET processing_status = 'error', processing_error = ? WHERE source = ? AND external_id = ?",
                                (truncate(f"{type(exc).__name__}: {exc}", 500), post.source, post.external_id),
                            )
                    except Exception:
                        pass
                if cancelled:
                    break

            duration_ms = int((time.perf_counter() - t0) * 1000)
            message_parts = list(result.notes)
            if result.error:
                message_parts.append(result.error)
            if limit_reached:
                message_parts.append(f"Достигнут лимит новых публикаций за запуск ({self.settings.max_posts_per_run}).")
            if updated_posts:
                message_parts.append(f"Обновлено существующих публикаций: {updated_posts}.")
            if analysis_errors:
                message_parts.append(f"Ошибок анализа: {analysis_errors}.")
            if cancelled:
                message_parts.append("Остановлено пользователем.")
            status = result.status
            if (analysis_errors or cancelled) and status == "ok":
                status = "partial"
            errors_count = analysis_errors + (1 if result.status == "partial" and result.error else 0) + (1 if result.status == "unavailable" else 0)
            summary = SourceRunSummary(
                source=adapter.key, label=label, status=status, fetched=fetched,
                new_posts=new_posts, updated_posts=updated_posts, new_leads=new_leads,
                duplicates=duplicates, errors=errors_count, duration_ms=duration_ms,
                message="; ".join(p for p in message_parts if p),
            )
            report.source_results.append(summary)
            report.fetched += fetched
            report.new_posts += new_posts
            report.duplicates += duplicates
            report.errors += analysis_errors
            report.drafts_created += drafts
            self.repo.record_source_run(
                source=adapter.key, started_at=started, finished_at=utcnow(), status=status,
                fetched=fetched, new_posts=new_posts, new_leads=new_leads, duplicates=duplicates,
                errors=errors_count, message=summary.message, duration_ms=duration_ms,
            )
            if cancelled:
                break

        report.cancelled = cancelled

        if new_lead_ids:
            cards: list[LeadCard] = []
            for lead_id in new_lead_ids:
                card = self.repo.get_lead(lead_id)
                if card:
                    cards.append(card)
            cards.sort(key=lambda c: c.score, reverse=True)
            report.top_leads = [
                {
                    "id": c.id, "score": c.score, "source": c.source,
                    "source_label": c.source_label, "title": c.title,
                    "summary": c.task_summary, "url": c.url,
                    "budget_stated": c.budget_stated, "urgency": c.urgency,
                    "reply_draft": bool(c.reply), "lead_type": c.lead_type,
                }
                for c in cards[:5]
            ]

        if notify and not cancelled:
            try:
                notify_result: NotifyResult = self.notifier.notify_new_leads()
                report.notification_status = notify_result.status
                report.notifications_sent = notify_result.sent_count
                report.notification_error = notify_result.error
                if notify_result.status == "failed":
                    self._event("notifications", f"Не удалось отправить дайджест: {notify_result.error}", level="error")
            except Exception as exc:
                logger.exception("Notification step failed")
                report.notification_status = "failed"
                report.notification_error = f"{type(exc).__name__}: {truncate(str(exc), 160)}"
                report.errors += 1
                self._event("notifications", f"Ошибка уведомлений: {report.notification_error}", level="error")
        elif cancelled:
            report.notification_status = "cancelled"

        report.llm_calls = int(getattr(self.analyzer, "llm_calls", 0))
        report.llm_fallbacks = int(getattr(self.analyzer, "fallbacks", 0))
        report.llm_last_error = getattr(self.analyzer, "last_error", None)
        if report.llm_fallbacks:
            self._event(
                "llm",
                f"Qwen: {report.llm_fallbacks} вызов(ов) завершились fallback на локальный анализ. {report.llm_last_error or ''}".strip(),
                level="warning",
            )
        report.finished_at = utcnow()
        report.duration_ms = int((time.perf_counter() - run_start) * 1000)
        self._event(
            "search",
            report.summary_text().replace("\n", " · "),
            level="warning" if (cancelled or report.errors) else "info",
            meta={
                "new_posts": report.new_posts, "updated_posts": report.updated_posts,
                "commercial_leads": report.commercial_leads, "errors": report.errors,
                "cancelled": cancelled, "duration_ms": report.duration_ms,
            },
        )
        return report
