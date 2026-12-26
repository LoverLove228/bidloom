"""Background Telegram monitoring (polling for new messages in enabled sources).

The monitor is a cooperative loop in a daemon thread:
  * every N minutes (telegram_check_interval_minutes) it runs the pipeline with
    only the Telegram adapter;
  * the adapter reads only messages newer than each source's last_message_id,
    and the SQLite ledger guarantees that no message is ingested twice;
  * Stop sets a threading.Event and a DB flag; the current network call finishes
    and already fetched leads are saved;
  * FloodWait reported by Telegram pauses the loop for the required time instead
    of retrying aggressively.
"""

from __future__ import annotations

import logging
import re
import threading
from typing import Any, Callable

from ..config import Settings, live_settings
from ..db import Database
from ..utils import from_iso, to_iso, truncate, utcnow

logger = logging.getLogger(__name__)

KEY_STATUS = "telegram_monitor.status"
KEY_STARTED_AT = "telegram_monitor.started_at"
KEY_LAST_CYCLE_AT = "telegram_monitor.last_cycle_at"
KEY_LAST_SUMMARY = "telegram_monitor.last_summary"
KEY_CYCLES = "telegram_monitor.cycles"
KEY_FAILURES = "telegram_monitor.failures"
KEY_STOP_REQUESTED = "telegram_monitor.stop_requested"


class TelegramMonitorJob:
    def __init__(
        self,
        repo: Database,
        *,
        pipeline_factory: Callable[[Settings, Database], Any] | None = None,
        settings_loader: Callable[[Database], Settings] = live_settings,
    ):
        self.repo = repo
        self._pipeline_factory = pipeline_factory
        self._settings_loader = settings_loader
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None
        self.last_report: Any = None

    # ---------------------------------------------------------------- helpers
    def is_running(self) -> bool:
        with self._lock:
            return bool(self._thread is not None and self._thread.is_alive())

    def _db_stop_requested(self) -> bool:
        try:
            return self.repo.get_setting(KEY_STOP_REQUESTED) == "1"
        except Exception:
            return False

    def _make_pipeline(self, settings: Settings) -> Any:
        if self._pipeline_factory is not None:
            return self._pipeline_factory(settings, self.repo)
        from ..pipeline import CollectionPipeline
        from ..sources.telegram_source import TelegramAdapter

        adapter = TelegramAdapter(settings, settings.source_cfg("telegram"))
        adapter.repo = self.repo
        return CollectionPipeline(settings, self.repo, adapters=[adapter])

    @staticmethod
    def _flood_pause_seconds(report: Any) -> int:
        text = " ".join(str(getattr(r, "message", "") or "") for r in getattr(report, "source_results", []) or [])
        if "FloodWait" not in text:
            return 0
        match = re.search(r"FloodWait[^\d]{0,40}(\d+)", text)
        wait = int(match.group(1)) if match else 60
        return max(5, min(3600, wait + 5))

    # ---------------------------------------------------------------- control
    def start(self, *, notify: bool = True) -> tuple[bool, str]:
        with self._lock:
            if self.is_running():
                return False, "Мониторинг Telegram уже запущен."
            try:
                from .store import TelegramSourceStore, bootstrap_telegram_sources, ensure_default_keywords

                settings = self._settings_loader(self.repo)
                bootstrap_telegram_sources(settings, self.repo)
                ensure_default_keywords(self.repo)
                if not TelegramSourceStore(self.repo).list_sources(enabled_only=True):
                    return False, "Нет включённых Telegram-источников. Добавьте канал или группу в разделе «Telegram-источники»."
            except Exception as exc:
                return False, f"Не удалось подготовить мониторинг: {exc}"
            self.repo.set_setting(KEY_STOP_REQUESTED, "0")
            self.repo.set_setting(KEY_STATUS, "running")
            self.repo.set_setting(KEY_STARTED_AT, to_iso(utcnow()))
            event = threading.Event()
            self._stop_event = event
            thread = threading.Thread(
                target=self._loop, kwargs={"notify": notify, "stop_event": event},
                name="bidloom-telegram-monitor", daemon=True,
            )
            self._thread = thread
            try:
                self.repo.add_event("telegram", "Запущен мониторинг новых сообщений Telegram.", level="info")
            except Exception:
                pass
            thread.start()
            interval = self._interval_minutes(self._settings_loader(self.repo))
            return True, f"Мониторинг Telegram запущен. Проверка новых сообщений каждые {interval} мин."

    def _interval_minutes(self, settings: Settings) -> int:
        try:
            return max(1, min(1440, int(settings.telegram_check_interval_minutes)))
        except (TypeError, ValueError):
            return 15

    def _loop(self, *, notify: bool, stop_event: threading.Event) -> None:
        cycle = 0
        try:
            first = True
            while not stop_event.is_set() and not self._db_stop_requested():
                settings = self._settings_loader(self.repo)
                interval = self._interval_minutes(settings)
                started = utcnow()
                summary = ""
                report = None
                failures = 0
                try:
                    pipeline = self._make_pipeline(settings)
                    report = pipeline.run(
                        source_keys=["telegram"],
                        notify=notify,
                        cancel_event=stop_event,
                        cancel_check=self._db_stop_requested,
                    )
                    self.last_report = report
                    summary = report.summary_text()
                except Exception as exc:
                    logger.exception("Telegram monitor cycle failed")
                    failures = 1
                    summary = f"Ошибка цикла мониторинга: {type(exc).__name__}: {truncate(str(exc), 300)}"
                    try:
                        self.repo.add_event("telegram", summary, level="error")
                    except Exception:
                        pass
                cycle += 1
                try:
                    self.repo.set_setting(KEY_LAST_CYCLE_AT, to_iso(utcnow()))
                    self.repo.set_setting(KEY_LAST_SUMMARY, truncate(summary, 1500))
                    self.repo.set_setting(KEY_CYCLES, cycle)
                    if failures:
                        self.repo.set_setting(KEY_FAILURES, int(self.repo.get_setting(KEY_FAILURES) or 0) + failures)
                except Exception:
                    pass
                if stop_event.is_set() or self._db_stop_requested():
                    break
                sleep_seconds = interval * 60
                if first:
                    # After the initial scan wait the full interval before the next poll.
                    first = False
                flood_wait = self._flood_pause_seconds(report) if report is not None else 0
                if flood_wait:
                    sleep_seconds = max(sleep_seconds, flood_wait)
                    try:
                        self.repo.add_event(
                            "telegram", f"FloodWait: мониторинг приостановлен на {sleep_seconds} с.", level="warning"
                        )
                    except Exception:
                        pass
                if stop_event.wait(timeout=min(sleep_seconds, 5.0)):
                    break
                remaining = sleep_seconds - 5.0
                while remaining > 0 and not stop_event.is_set() and not self._db_stop_requested():
                    step = min(5.0, remaining)
                    if stop_event.wait(timeout=step):
                        break
                    remaining -= step
        finally:
            try:
                self.repo.set_setting(KEY_STATUS, "stopped")
                self.repo.set_setting(KEY_STOP_REQUESTED, "0")
            except Exception:
                pass

    def request_stop(self) -> tuple[bool, str]:
        with self._lock:
            if self.is_running():
                # Persist the request BEFORE waking the thread so its finally-block
                # (status=stopped) cannot race with these writes.
                self.repo.set_setting(KEY_STOP_REQUESTED, "1")
                self.repo.set_setting(KEY_STATUS, "stopping")
                if self._stop_event is not None:
                    self._stop_event.set()
                return True, "Останавливаю мониторинг Telegram: текущий запрос завершится, найденное сохранится."
            return False, "Мониторинг Telegram сейчас не запущен."

    def wait(self, timeout: float | None = None) -> None:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def status(self) -> dict[str, Any]:
        running = self.is_running()
        stored = self.repo.get_setting(KEY_STATUS) or "idle"
        if not running and stored in {"running", "stopping"}:
            stored = "interrupted"
            try:
                self.repo.set_setting(KEY_STATUS, "stopped")
                self.repo.set_setting(KEY_STOP_REQUESTED, "0")
            except Exception:
                pass
        return {
            "running": running,
            "status": stored,
            "started_at": from_iso(self.repo.get_setting(KEY_STARTED_AT)),
            "last_cycle_at": from_iso(self.repo.get_setting(KEY_LAST_CYCLE_AT)),
            "last_summary": self.repo.get_setting(KEY_LAST_SUMMARY) or "",
            "cycles": int(self.repo.get_setting(KEY_CYCLES) or 0),
            "failures": int(self.repo.get_setting(KEY_FAILURES) or 0),
        }
