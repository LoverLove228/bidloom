"""Background scheduler powered by APScheduler (persistent interval in SQLite).

Run as a separate process:
    python -m bidloom.cli run-scheduler

The scheduler persists its interval, heartbeat and next-run time in the
`settings` table. On restart it reloads the interval; if the next scheduled run
was missed while the process was down, it runs collection immediately.
"""

from __future__ import annotations

import inspect
import json
import logging
import threading
from datetime import timedelta
from typing import Any

from apscheduler.events import EVENT_JOB_ERROR, EVENT_JOB_EXECUTED, EVENT_JOB_MISSED, JobEvent
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.interval import IntervalTrigger

from .config import Settings
from .db import Database
from .pipeline import CollectionPipeline, RunReport
from .utils import from_iso, to_iso, truncate, utcnow

logger = logging.getLogger(__name__)

KEY_INTERVAL = "scheduler_interval_minutes"
KEY_HEARTBEAT = "scheduler_heartbeat_at"
KEY_NEXT_RUN = "scheduler_next_run_at"
KEY_STATUS = "scheduler_status"
KEY_LAST_REPORT = "scheduler_last_report_json"
KEY_LAST_COLLECTION = "scheduler_last_collection_at"
KEY_CANCEL_REQUESTED = "search_cancel_requested"


class SchedulerService:
    def __init__(self, settings: Settings, repo: Database, *, pipeline_factory=None):
        self.settings = settings
        self.repo = repo
        self._scheduler: BackgroundScheduler | None = None
        self._lock = threading.RLock()
        self._pipeline_factory = pipeline_factory or (lambda: CollectionPipeline(settings, repo))
        self._heartbeat_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self.last_report: RunReport | None = None

    # ----------------------------------------------------------- interval IO
    def _clamp_interval(self, minutes: float) -> int:
        minimum = max(1, int(self.settings.scheduler_min_interval_minutes))
        return int(max(minimum, min(7 * 24 * 60, round(float(minutes)))))

    def read_interval(self) -> int:
        raw = self.repo.get_setting(KEY_INTERVAL)
        try:
            value = float(raw) if raw is not None else float(self.settings.scheduler_interval_minutes)
        except (TypeError, ValueError):
            value = float(self.settings.scheduler_interval_minutes)
        return self._clamp_interval(value)

    def set_interval(self, minutes: float) -> int:
        value = self._clamp_interval(minutes)
        self.repo.set_setting(KEY_INTERVAL, value)
        with self._lock:
            if self._scheduler and self._scheduler.running:
                self._reschedule_locked(value)
        return value

    # -------------------------------------------------------------- lifecycle
    @property
    def running(self) -> bool:
        return bool(self._scheduler and self._scheduler.running)

    @property
    def next_run_time(self):
        if not self.running:
            return None
        job = self._scheduler.get_job("collect")
        return getattr(job, "next_run_time", None) if job else None

    def start(self, *, immediate: bool | None = None) -> None:
        """Start scheduler. interval is restored from DB; missed runs catch up."""
        with self._lock:
            if self.running:
                return
            now = utcnow()
            interval = self.read_interval()
            self.repo.set_setting(KEY_INTERVAL, interval)
            if immediate is None:
                immediate = bool(self.settings.scheduler_run_on_start)
                next_planned = from_iso(self.repo.get_setting(KEY_NEXT_RUN))
                last_collection = from_iso(self.repo.get_setting(KEY_LAST_COLLECTION))
                if last_collection is None and next_planned is None:
                    immediate = True
                elif next_planned is not None and next_planned <= now:
                    immediate = True
                elif last_collection is not None and last_collection + timedelta(minutes=interval) <= now:
                    immediate = True

            scheduler = BackgroundScheduler(timezone="UTC", job_defaults={"coalesce": True, "max_instances": 1, "misfire_grace_time": 300})
            trigger = IntervalTrigger(minutes=interval, timezone="UTC")
            scheduler.add_job(
                self._run_collection_job,
                trigger=trigger,
                id="collect",
                name="Bidloom collection",
                replace_existing=True,
                next_run_time=now if immediate else None,
            )
            scheduler.add_job(
                self._sync_job,
                trigger=IntervalTrigger(seconds=15, timezone="UTC"),
                id="sync",
                name="Scheduler sync/heartbeat",
                replace_existing=True,
            )
            scheduler.add_listener(self._on_job_event, EVENT_JOB_EXECUTED | EVENT_JOB_ERROR | EVENT_JOB_MISSED)
            self._scheduler = scheduler
            self._stop_event.clear()
            scheduler.start()
            self.repo.set_setting(KEY_STATUS, "running")
            self.repo.set_setting(KEY_HEARTBEAT, to_iso(utcnow()))
            self._persist_next_run()
            self._start_heartbeat_thread()
            logger.info("Scheduler started: interval=%s min, immediate=%s", interval, immediate)

    def _start_heartbeat_thread(self) -> None:
        if self._heartbeat_thread and self._heartbeat_thread.is_alive():
            return

        def beat() -> None:
            while not self._stop_event.wait(10.0):
                if not self.running:
                    break
                try:
                    self.repo.set_setting(KEY_HEARTBEAT, to_iso(utcnow()))
                    with self._lock:
                        if self.running:
                            self._sync_locked()
                            self._persist_next_run()
                except Exception:
                    logger.exception("Scheduler heartbeat failed")

        self._heartbeat_thread = threading.Thread(target=beat, name="bidloom-heartbeat", daemon=True)
        self._heartbeat_thread.start()

    def stop(self) -> None:
        with self._lock:
            self._stop_event.set()
            if self._scheduler and self._scheduler.running:
                self._scheduler.shutdown(wait=False)
            self._scheduler = None
            self.repo.set_setting(KEY_STATUS, "stopped")
            self.repo.set_setting(KEY_HEARTBEAT, to_iso(utcnow()))
        logger.info("Scheduler stopped")

    # ---------------------------------------------------------------- jobs
    def _cancel_requested(self) -> bool:
        try:
            return self.repo.get_setting(KEY_CANCEL_REQUESTED) == "1"
        except Exception:
            return False

    def _run_collection_job(self) -> None:
        started = utcnow()
        try:
            self.repo.set_setting(KEY_LAST_COLLECTION, to_iso(started))
            self.repo.set_setting(KEY_CANCEL_REQUESTED, "0")
            pipeline = self._pipeline_factory()
            kwargs: dict[str, Any] = {"notify": True}
            try:
                if "cancel_check" in inspect.signature(pipeline.run).parameters:
                    kwargs["cancel_check"] = self._cancel_requested
            except (TypeError, ValueError):
                pass
            report = pipeline.run(**kwargs)
            self.last_report = report
            payload = {
                "started_at": to_iso(report.started_at),
                "finished_at": to_iso(report.finished_at),
                "duration_ms": report.duration_ms,
                "new_posts": report.new_posts,
                "commercial_leads": report.commercial_leads,
                "high_score_leads": report.high_score_leads,
                "drafts_created": report.drafts_created,
                "errors": report.errors,
                "notification_status": report.notification_status,
                "notifications_sent": report.notifications_sent,
                "summary": report.summary_text(),
            }
            self.repo.set_setting(KEY_LAST_REPORT, json.dumps(payload, ensure_ascii=False))
            self.repo.set_setting(KEY_HEARTBEAT, to_iso(utcnow()))
        except Exception as exc:
            logger.exception("Scheduled collection failed")
            payload = {
                "started_at": to_iso(started),
                "finished_at": to_iso(utcnow()),
                "error": truncate(f"{type(exc).__name__}: {exc}", 500),
                "summary": f"Ошибка планового запуска: {type(exc).__name__}",
            }
            try:
                self.repo.set_setting(KEY_LAST_REPORT, json.dumps(payload, ensure_ascii=False))
                self.repo.set_setting(KEY_HEARTBEAT, to_iso(utcnow()))
            except Exception:
                pass
        finally:
            with self._lock:
                if self.running:
                    self._sync_locked()
                    self._persist_next_run()

    def _sync_locked(self) -> None:
        desired = self.read_interval()
        job = self._scheduler.get_job("collect") if self.running else None
        if job is not None:
            current = getattr(job.trigger, "interval", None)
            current_minutes = current.total_seconds() / 60.0 if current is not None else None
            if current_minutes is None or abs(current_minutes - desired) > 0.01:
                self._reschedule_locked(desired)
        self.repo.set_setting(KEY_HEARTBEAT, to_iso(utcnow()))

    def _reschedule_locked(self, interval: int) -> None:
        if not self.running:
            return
        self._scheduler.reschedule_job("collect", trigger=IntervalTrigger(minutes=interval, timezone="UTC"))
        self._persist_next_run()
        logger.info("Scheduler interval updated to %s min", interval)

    def _sync_job(self) -> None:
        with self._lock:
            if self.running:
                self._sync_locked()
                self._persist_next_run()

    def _persist_next_run(self) -> None:
        nxt = self.next_run_time
        if nxt is not None:
            self.repo.set_setting(KEY_NEXT_RUN, to_iso(nxt))

    def _on_job_event(self, event: JobEvent) -> None:
        if getattr(event, "job_id", None) == "collect":
            self.repo.set_setting(KEY_HEARTBEAT, to_iso(utcnow()))
            if event.exception:
                logger.error("Scheduled job exception: %s", event.exception)

    # -------------------------------------------------------------- status
    def status(self) -> dict[str, Any]:
        """Read scheduler liveness from DB (safe to call from Streamlit process)."""
        heartbeat = from_iso(self.repo.get_setting(KEY_HEARTBEAT))
        next_run = from_iso(self.repo.get_setting(KEY_NEXT_RUN))
        now = utcnow()
        age = (now - heartbeat).total_seconds() if heartbeat else None
        running = bool(self.repo.get_setting(KEY_STATUS) == "running" and age is not None and age <= 45)
        return {
            "running": running,
            "heartbeat_at": heartbeat,
            "heartbeat_age_seconds": age,
            "next_run_at": next_run,
            "interval_minutes": self.read_interval(),
            "last_report": self.get_last_report(),
        }

    def get_last_report(self) -> dict[str, Any] | None:
        raw = self.repo.get_setting(KEY_LAST_REPORT)
        if not raw:
            return None
        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
        except ValueError:
            return None
