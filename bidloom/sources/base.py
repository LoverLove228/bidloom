"""Base classes and HTTP helpers for source adapters."""

from __future__ import annotations

import logging
import time
import urllib.robotparser
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, ClassVar
from urllib.parse import urlsplit

import httpx

from ..config import Settings
from ..models import FetchResult, RawPost
from ..utils import ensure_utc, normalize_text, truncate

logger = logging.getLogger(__name__)

API_UA = "Bidloom/0.1 (local lead discovery; respectful public API client)"
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)

_RETRY_STATUS = {429, 500, 502, 503, 504}


class SourceHTTPError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _sleep(seconds: float) -> None:
    time.sleep(max(0.0, seconds))


def http_request(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json_body: Any = None,
    data: Any = None,
    auth: Any = None,
    timeout: float = 25.0,
    retries: int = 3,
    backoff: float = 1.4,
) -> httpx.Response:
    """HTTP request with bounded retries. Never bypasses access controls."""
    last_error: Exception | None = None
    attempts = max(1, int(retries))
    for attempt in range(attempts):
        try:
            with httpx.Client(timeout=timeout, follow_redirects=True) as client:
                response = client.request(
                    method, url, headers=headers, params=params, json=json_body, data=data, auth=auth
                )
            if response.status_code in _RETRY_STATUS and attempt < attempts - 1:
                retry_after = response.headers.get("Retry-After")
                delay = backoff ** (attempt + 1)
                if retry_after and retry_after.strip().isdigit():
                    delay = min(15.0, max(delay, float(retry_after)))
                logger.info("HTTP %s for %s — retry in %.1fs", response.status_code, url, delay)
                _sleep(delay)
                continue
            if response.status_code == 401:
                raise SourceHTTPError("Требуется авторизация источника (HTTP 401).", 401)
            if response.status_code == 403:
                raise SourceHTTPError("Источник запретил доступ (HTTP 403). Обход ограничений не выполняется.", 403)
            if response.status_code == 404:
                raise SourceHTTPError("Ресурс не найден (HTTP 404).", 404)
            if response.status_code == 429:
                raise SourceHTTPError("Исчерпан лимит запросов источника (HTTP 429).", 429)
            if response.status_code >= 400:
                raise SourceHTTPError(f"Источник вернул HTTP {response.status_code}.", response.status_code)
            return response
        except SourceHTTPError:
            raise
        except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
            last_error = exc
            if attempt < attempts - 1:
                _sleep(backoff ** (attempt + 1))
                continue
            raise SourceHTTPError(f"Сетевая ошибка: {type(exc).__name__}: {truncate(str(exc), 120)}") from exc
    raise SourceHTTPError(f"Не удалось выполнить запрос: {type(last_error).__name__ if last_error else 'unknown'}")


def http_get_json(url: str, **kwargs: Any) -> Any:
    response = http_request("GET", url, **kwargs)
    try:
        return response.json()
    except ValueError as exc:
        raise SourceHTTPError("Источник вернул не JSON.") from exc


def http_get_text(url: str, **kwargs: Any) -> str:
    response = http_request("GET", url, **kwargs)
    return response.text


def parse_date(value: Any) -> datetime | None:
    """Parse RSS / ISO / epoch values into an aware UTC datetime."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return ensure_utc(value)
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(float(value), tz=UTC)
        except (OverflowError, OSError, ValueError):
            return None
    text = str(value).strip()
    if not text:
        return None
    if text.isdigit():
        try:
            return datetime.fromtimestamp(int(text), tz=UTC)
        except (OverflowError, OSError, ValueError):
            return None
    try:
        parsed = parsedate_to_datetime(text)
        return ensure_utc(parsed)
    except (TypeError, ValueError):
        pass
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return ensure_utc(parsed)
    except ValueError:
        return None


class RobotsChecker:
    """Small cached robots.txt checker for HTML pages (not API calls)."""

    def __init__(self, *, enabled: bool = True, timeout: float = 10.0):
        self.enabled = enabled
        self.timeout = timeout
        self._cache: dict[str, urllib.robotparser.RobotFileParser | None] = {}

    def allowed(self, url: str, user_agent: str = API_UA) -> bool:
        if not self.enabled:
            return True
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"} or not parts.netloc:
            return True
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._cache:
            parser: urllib.robotparser.RobotFileParser | None = None
            try:
                response = http_request(
                    "GET", f"{origin}/robots.txt", headers={"User-Agent": user_agent}, timeout=self.timeout, retries=1
                )
                if response.status_code == 200:
                    parser = urllib.robotparser.RobotFileParser()
                    parser.parse(response.text.splitlines())
                else:
                    parser = None
            except SourceHTTPError as exc:
                if exc.status in {404, 410}:
                    parser = None
                else:
                    # If robots.txt itself is forbidden, treat as disallowed to stay conservative.
                    self._cache[origin] = "disallow"  # type: ignore[assignment]
                    return False
            self._cache[origin] = parser
        cached = self._cache[origin]
        if cached == "disallow":
            return False
        if cached is None:
            return True
        try:
            return bool(cached.can_fetch(user_agent, url))
        except Exception:
            return False


class SourceAdapter(ABC):
    key: ClassVar[str] = "base"
    label: ClassVar[str] = "Base"
    kind: ClassVar[str] = ""

    def __init__(self, settings: Settings, cfg: dict[str, Any] | None = None):
        self.settings = settings
        self.cfg = cfg or {}

    def is_enabled(self) -> bool:
        return bool(self.cfg.get("enabled", True))

    def describe(self) -> dict[str, Any]:
        return {"key": self.key, "label": self.label, "kind": self.kind, "enabled": self.is_enabled()}

    @abstractmethod
    def fetch(self, *, limit: int | None = None) -> FetchResult:
        raise NotImplementedError

    def fetch_safe(self, *, limit: int | None = None) -> FetchResult:
        """Run fetch and convert any error into an explicit unavailable result."""
        if not self.is_enabled():
            return FetchResult(source=self.key, status="disabled", error="Источник отключён в config/sources.json")
        try:
            result = self.fetch(limit=limit)
            result.source = self.key
            if result.raw_count == 0:
                result.raw_count = len(result.posts)
            return result
        except SourceHTTPError as exc:
            logger.warning("Source %s unavailable: %s", self.key, exc)
            return FetchResult(source=self.key, status="unavailable", error=str(exc))
        except Exception as exc:  # pragma: no cover - defensive isolation per source
            logger.exception("Source %s crashed", self.key)
            return FetchResult(source=self.key, status="unavailable", error=f"Внутренняя ошибка адаптера: {type(exc).__name__}: {truncate(str(exc), 160)}")

    @staticmethod
    def make_post(
        *,
        source: str,
        source_label: str,
        external_id: str,
        url: str,
        title: str = "",
        body: str = "",
        **kwargs: Any,
    ) -> RawPost:
        return RawPost(
            source=source,
            source_label=source_label,
            external_id=str(external_id),
            url=url,
            title=normalize_text(title),
            body=normalize_text(body),
            **kwargs,
        )


def extract_balanced_json(text: str) -> Any:
    """Extract a JSON object/array embedded in HTML/JS (e.g. Next.js data)."""
    import json

    stripped = text.strip()
    try:
        return json.loads(stripped)
    except ValueError:
        pass
    for marker in ("{", "["):
        start = stripped.find(marker)
        if start < 0:
            continue
        # Try progressively trimmed endings from the last closing bracket.
        end = stripped.rfind("}" if marker == "{" else "]")
        while end > start:
            try:
                return json.loads(stripped[start : end + 1])
            except ValueError:
                end = stripped.rfind("}" if marker == "{" else "]", start, end)
    raise ValueError("JSON not found")
