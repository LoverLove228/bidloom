"""Background search job used by the Streamlit UI.

Search must never block the interface. The manager runs CollectionPipeline in a
daemon thread, persists status/report in SQLite and supports cooperative stop:
  * in-process: threading.Event passed to the pipeline;
  * cross-process (scheduler): `search_cancel_requested=1` flag in SQLite.
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any, Callable

from .config import Settings, live_settings
from .db import Database
from .utils import from_iso, to_iso, truncate, utcnow

logger = logging.getLogger(__name__)

KEY_STATUS = "search.status"
KEY_STARTED_AT = "search.started_at"
KEY_FINISHED_AT = "search.finished_at"
KEY_MESSAGE = "search.message"
KEY_REPORT = "search.last_report_json"
KEY_SOURCES = "search.source_keys"
KEY_CANCEL_REQUESTED = "search_cancel_requested"


class SearchJobManager:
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
        self._cancel_event: threading.Event | None = None
        self._last_report: Any = None

    # ------------------------------------------------------------- helpers
    def _make_pipeline(self, settings: Settings) -> Any:
        if self._pipeline_factory is not None:
            return self._pipeline_factory(settings, self.repo)
        from .pipeline import CollectionPipeline

        return CollectionPipeline(settings, self.repo)

    def is_running(self) -> bool:
        with self._lock:
            return bool(self._thread is not None and self._thread.is_alive())

    def _db_cancel_check(self) -> bool:
        try:
            return self.repo.get_setting(KEY_CANCEL_REQUESTED) == "1"
        except Exception:
            return False

    # --------------------------------------------------------------- public
    def start(self, *, source_keys: list[str] | None = None, notify: bool = True) -> tuple[bool, str]:
        with self._lock:
            if self.is_running():
                return False, "Поиск уже выполняется. Дождитесь завершения или нажмите «Остановить поиск»."
            self.repo.set_setting(KEY_CANCEL_REQUESTED, "0")
            self.repo.set_setting(KEY_STATUS, "running")
            self.repo.set_setting(KEY_STARTED_AT, to_iso(utcnow()))
            self.repo.set_setting(KEY_FINISHED_AT, "")
            self.repo.set_setting(KEY_MESSAGE, "Поиск запущен в фоне…")
            self.repo.set_setting(KEY_REPORT, "")
            self.repo.set_setting(KEY_SOURCES, json.dumps(source_keys or [], ensure_ascii=False))
            cancel_event = threading.Event()
            self._cancel_event = cancel_event
            thread = threading.Thread(
                target=self._run,
                kwargs={"source_keys": source_keys, "notify": notify, "cancel_event": cancel_event},
                name="bidloom-search-job",
                daemon=True,
            )
            self._thread = thread
            try:
                self.repo.add_event(
                    "search",
                    "Запущен фоновый поиск" + (f" (источники: {', '.join(source_keys)})" if source_keys else " по всем включённым источникам") + ".",
                    level="info",
                )
            except Exception:
                pass
            thread.start()
            return True, "Поиск запущен в фоне. Интерфейс остаётся доступным."

    def _run(self, *, source_keys: list[str] | None, notify: bool, cancel_event: threading.Event) -> None:
        try:
            settings = self._settings_loader(self.repo)
            pipeline = self._make_pipeline(settings)
            report = pipeline.run(
                source_keys=source_keys,
                notify=notify,
                cancel_event=cancel_event,
                cancel_check=self._db_cancel_check,
            )
            with self._lock:
                self._last_report = report
            status = "cancelled" if report.cancelled else "finished"
            summary = report.summary_text()
            self.repo.set_setting(KEY_STATUS, status)
            self.repo.set_setting(KEY_FINISHED_AT, to_iso(utcnow()))
            self.repo.set_setting(KEY_MESSAGE, truncate(summary, 1500))
            self.repo.set_setting(KEY_REPORT, json.dumps(report.to_dict(), ensure_ascii=False, default=str))
        except Exception as exc:
            logger.exception("Background search job failed")
            message = f"Ошибка фонового поиска: {type(exc).__name__}: {truncate(str(exc), 400)}"
            try:
                self.repo.set_setting(KEY_STATUS, "error")
                self.repo.set_setting(KEY_FINISHED_AT, to_iso(utcnow()))
                self.repo.set_setting(KEY_MESSAGE, message)
                self.repo.add_event("search", message, level="error")
            except Exception:
                pass
        finally:
            try:
                self.repo.set_setting(KEY_CANCEL_REQUESTED, "0")
            except Exception:
                pass

    def request_stop(self) -> tuple[bool, str]:
        with self._lock:
            running = self.is_running()
            if running:
                # Persist the request BEFORE waking the thread to avoid a race with its finally-block.
                self.repo.set_setting(KEY_CANCEL_REQUESTED, "1")
                self.repo.set_setting(KEY_STATUS, "stopping")
                self.repo.set_setting(KEY_MESSAGE, "Останавливаю поиск: завершаю текущий запрос и сохраняю найденное…")
                if self._cancel_event is not None:
                    self._cancel_event.set()
                return True, "Останавливаю поиск. Уже найденные лиды сохранятся; текущий сетевой запрос завершится в течение нескольких секунд."
            # Background scheduler in another process may be running.
            if self.repo.get_setting(KEY_STATUS) == "running":
                self.repo.set_setting(KEY_CANCEL_REQUESTED, "1")
                return True, "Поиск выполняется фоновым планировщиком — запрошена остановка после текущего запроса."
            return False, "Активный поиск сейчас не запущен."

    def wait(self, timeout: float | None = None) -> None:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def status(self) -> dict[str, Any]:
        running = self.is_running()
        stored = self.repo.get_setting(KEY_STATUS) or "idle"
        message = self.repo.get_setting(KEY_MESSAGE) or ""
        started_at = from_iso(self.repo.get_setting(KEY_STARTED_AT))
        finished_at = from_iso(self.repo.get_setting(KEY_FINISHED_AT))
        if not running and stored in {"running", "stopping"}:
            # The app was restarted while a background thread was running.
            stored = "interrupted"
            message = "Поиск был прерван перезапуском приложения. Нажмите «Начать поиск», чтобы запустить снова."
            try:
                self.repo.set_setting(KEY_STATUS, stored)
                self.repo.set_setting(KEY_MESSAGE, message)
                self.repo.set_setting(KEY_CANCEL_REQUESTED, "0")
            except Exception:
                pass
        report: dict[str, Any] | None = None
        raw_report = self.repo.get_setting(KEY_REPORT)
        if raw_report:
            try:
                parsed = json.loads(raw_report)
                report = parsed if isinstance(parsed, dict) else None
            except ValueError:
                report = None
        return {
            "running": running,
            "status": stored,
            "message": message,
            "started_at": started_at,
            "finished_at": finished_at,
            "report": report,
            "source_keys": self._load_sources(),
        }

    def _load_sources(self) -> list[str]:
        try:
            parsed = json.loads(self.repo.get_setting(KEY_SOURCES) or "[]")
            return [str(x) for x in parsed] if isinstance(parsed, list) else []
        except ValueError:
            return []
