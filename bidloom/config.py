"""Application configuration (environment + JSON source settings)."""

from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent
APP_DIR_NAME = "Bidloom"


def is_frozen() -> bool:
    """True inside a PyInstaller executable (one-file or one-folder)."""
    return bool(getattr(sys, "frozen", False))


def bundle_dir() -> Path:
    """Directory with read-only bundled resources (code, default config, UI)."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        return Path(meipass) if meipass else Path(sys.executable).resolve().parent
    return BASE_DIR


def app_data_root() -> Path:
    """Writable root for user data.

    Development: project directory (same as v2, so existing data/ stays in place).
    Frozen EXE / BIDLOOM_USE_APPDATA=1: %APPDATA%\\Bidloom on Windows
    (XDG data dir / ~/.local/share on other systems). Mutable data is never
    written into the PyInstaller temporary extraction folder.
    """
    override = (os.environ.get("BIDLOOM_DATA_ROOT") or "").strip()
    if override:
        return Path(override).expanduser()
    if is_frozen() or os.environ.get("BIDLOOM_USE_APPDATA", "").strip().lower() in {"1", "true", "yes"}:
        if os.name == "nt":
            base = (os.environ.get("APPDATA") or "").strip() or str(Path.home() / "AppData" / "Roaming")
            return Path(base) / APP_DIR_NAME
        xdg = (os.environ.get("XDG_DATA_HOME") or "").strip()
        return (Path(xdg) if xdg else Path.home() / ".local" / "share") / APP_DIR_NAME
    return BASE_DIR


def resolve_env_path() -> Path:
    """Path to the .env file with user settings/secrets (never bundled into exe)."""
    override = (os.environ.get("BIDLOOM_ENV_PATH") or "").strip()
    if override:
        return Path(override).expanduser()
    return app_data_root() / ".env"


ENV_PATH = resolve_env_path()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ENV_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Bidloom"
    data_dir: Path = Field(default_factory=lambda: app_data_root() / "data")
    db_path: Path | None = None
    sources_config_path: Path = Field(default_factory=lambda: app_data_root() / "config" / "sources.json")
    log_level: str = "INFO"

    # Pipeline / scoring thresholds
    min_score_to_show: float = 20.0
    min_score_for_reply: float = 45.0
    min_score_to_notify: float = 70.0
    notify_top_n: int = 5
    include_noncommercial_in_all: bool = True
    max_posts_per_run: int = 400

    # Local feedback learning
    feedback_learning_enabled: bool = True
    feedback_min_feature_samples: int = 2
    feedback_max_adjustment: float = 12.0

    # Qwen / compatible LLM (disabled by default; heuristics always work)
    llm_enabled: bool = False
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = Field(default="", repr=False)
    llm_model: str = "qwen3:8b"
    llm_timeout: float = 90.0
    llm_max_calls_per_run: int = 12
    llm_temperature: float = 0.1
    llm_force_all_candidates: bool = False

    # Optional public identity for generated replies (never invented)
    user_display_name: str = ""
    user_telegram: str = ""
    user_email: str = ""
    user_portfolio_url: str = ""

    # Telegram user account via Telethon (official API credentials)
    telegram_api_id: int = 0
    telegram_api_hash: str = Field(default="", repr=False)
    telegram_phone: str = ""
    telegram_session: str = "data/telegram_bidloom"

    # Telegram monitoring (runtime-editable, stored in SQLite settings)
    telegram_history_days: int = 30
    telegram_check_interval_minutes: int = 15
    telegram_limit_per_source: int = 200
    telegram_min_lead_score: float = 20.0

    # Telegram notifications via Bot API
    telegram_notify_bot_token: str = Field(default="", repr=False)
    telegram_notify_chat_id: str = ""

    # GitHub
    github_token: str = Field(default="", repr=False)

    # Reddit OAuth (script app: client id + secret)
    reddit_client_id: str = Field(default="", repr=False)
    reddit_client_secret: str = Field(default="", repr=False)
    reddit_user_agent: str = "Bidloom/0.1 (local lead discovery)"

    # HTTP
    http_timeout: float = 25.0
    http_retries: int = 3
    respect_robots_txt: bool = True
    public_preview_timeout: float = 10.0

    # Scheduler
    scheduler_interval_minutes: int = 30
    scheduler_min_interval_minutes: int = 5
    scheduler_run_on_start: bool = False

    @property
    def resolved_data_dir(self) -> Path:
        path = Path(self.data_dir)
        return path if path.is_absolute() else (app_data_root() / path)

    @property
    def resolved_db_path(self) -> Path:
        if self.db_path:
            path = Path(self.db_path)
            return path if path.is_absolute() else (app_data_root() / path)
        return self.resolved_data_dir / "bidloom.db"

    @property
    def resolved_sources_config_path(self) -> Path:
        path = Path(self.sources_config_path)
        return path if path.is_absolute() else (app_data_root() / path)

    @property
    def resolved_telegram_session(self) -> Path:
        path = Path(self.telegram_session)
        return path if path.is_absolute() else (app_data_root() / path)

    @property
    def resolved_env_path(self) -> Path:
        return resolve_env_path()

    @property
    def telegram_user_configured(self) -> bool:
        return bool(self.telegram_api_id and self.telegram_api_hash.strip())

    @property
    def notify_configured(self) -> bool:
        return bool(self.telegram_notify_bot_token.strip() and self.telegram_notify_chat_id.strip())

    @property
    def reddit_oauth_configured(self) -> bool:
        return bool(self.reddit_client_id.strip() and self.reddit_client_secret.strip())

    def ensure_sources_config(self) -> None:
        """Copy the bundled default sources.json on first run (frozen EXE / APPDATA)."""
        path = self.resolved_sources_config_path
        if path.exists():
            return
        default = bundle_dir() / "config" / "sources.json"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if default.exists() and default.resolve() != path.resolve():
                path.write_text(default.read_text(encoding="utf-8"), encoding="utf-8")
        except OSError:
            pass

    def ensure_dirs(self) -> None:
        self.resolved_data_dir.mkdir(parents=True, exist_ok=True)
        self.resolved_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.resolved_telegram_session.parent.mkdir(parents=True, exist_ok=True)
        self.resolved_sources_config_path.parent.mkdir(parents=True, exist_ok=True)
        self.ensure_sources_config()

    def load_sources(self) -> dict[str, Any]:
        """Load config/sources.json. Missing or invalid file -> empty config."""
        path = self.resolved_sources_config_path
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def source_cfg(self, key: str) -> dict[str, Any]:
        cfg = self.load_sources().get(key, {})
        return cfg if isinstance(cfg, dict) else {}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def clear_settings_cache() -> None:
    get_settings.cache_clear()


# Runtime-editable settings stored in the `settings` table as `config.<field>`.
# Secrets (API keys, tokens, passwords) are NEVER stored here — only in .env.
EDITABLE_CONFIG_FIELDS: dict[str, type] = {
    "min_score_to_show": float,
    "min_score_for_reply": float,
    "min_score_to_notify": float,
    "notify_top_n": int,
    "max_posts_per_run": int,
    "telegram_history_days": int,
    "telegram_check_interval_minutes": int,
    "telegram_limit_per_source": int,
    "telegram_min_lead_score": float,
    "feedback_learning_enabled": bool,
    "feedback_min_feature_samples": int,
    "feedback_max_adjustment": float,
    "llm_enabled": bool,
    "llm_base_url": str,
    "llm_model": str,
    "llm_timeout": float,
    "llm_max_calls_per_run": int,
    "llm_temperature": float,
    "llm_force_all_candidates": bool,
    "user_display_name": str,
    "user_telegram": str,
    "user_email": str,
    "user_portfolio_url": str,
    "http_timeout": float,
    "public_preview_timeout": float,
}

# Environment keys that the settings page may write to .env (never logged or shown back).
ENV_WRITABLE_KEYS: set[str] = {
    "LLM_API_KEY",
    "TELEGRAM_NOTIFY_BOT_TOKEN",
    "TELEGRAM_NOTIFY_CHAT_ID",
    "GITHUB_TOKEN",
    "REDDIT_CLIENT_ID",
    "REDDIT_CLIENT_SECRET",
    "TELEGRAM_API_ID",
    "TELEGRAM_API_HASH",
    "TELEGRAM_PHONE",
}


def _coerce_config_value(field: str, raw: Any) -> Any:
    typ = EDITABLE_CONFIG_FIELDS[field]
    if typ is bool:
        if isinstance(raw, bool):
            value = raw
        else:
            value = str(raw).strip().lower() in {"1", "true", "yes", "on", "да"}
    elif typ is int:
        value = int(float(raw))
    elif typ is float:
        value = float(raw)
    else:
        value = str(raw if raw is not None else "").strip()
        if "\n" in value or "\r" in value:
            raise ValueError(f"Недопустимый перевод строки в поле {field}")
        if len(value) > 500:
            raise ValueError(f"Слишком длинное значение поля {field}")
    # Safe bounds.
    bounds = {
        "min_score_to_show": (0, 100), "min_score_for_reply": (0, 100),
        "min_score_to_notify": (0, 100), "notify_top_n": (1, 20),
        "max_posts_per_run": (1, 2000), "feedback_min_feature_samples": (1, 100),
        "feedback_max_adjustment": (0, 30), "llm_timeout": (5, 600),
        "llm_max_calls_per_run": (0, 200), "llm_temperature": (0, 2),
        "http_timeout": (3, 180), "public_preview_timeout": (3, 60),
        "telegram_history_days": (1, 365), "telegram_check_interval_minutes": (1, 1440),
        "telegram_limit_per_source": (10, 1000), "telegram_min_lead_score": (0, 100),
    }
    if field in bounds and isinstance(value, (int, float)) and not isinstance(value, bool):
        lo, hi = bounds[field]
        value = max(lo, min(hi, value))
        if typ is int:
            value = int(value)
        else:
            value = float(value)
    return value


def save_config_overrides(repo: Any, updates: dict[str, Any]) -> dict[str, Any]:
    """Validate and persist runtime settings. Returns normalized values."""
    normalized: dict[str, Any] = {}
    for field, raw in updates.items():
        if field not in EDITABLE_CONFIG_FIELDS:
            raise KeyError(f"Настройка {field!r} не разрешена для изменения во время работы")
        value = _coerce_config_value(field, raw)
        normalized[field] = value
    for field, value in normalized.items():
        repo.set_setting(f"config.{field}", str(value))
    return normalized


def apply_db_overrides(settings: Settings, repo: Any) -> Settings:
    """Overlay runtime settings from SQLite onto a Settings object (in place)."""
    try:
        stored = repo.get_all_settings()
    except Exception:
        return settings
    for field in EDITABLE_CONFIG_FIELDS:
        key = f"config.{field}"
        if key not in stored:
            continue
        try:
            value = _coerce_config_value(field, stored[key])
            setattr(settings, field, value)
        except (TypeError, ValueError):
            continue
    return settings


def live_settings(repo: Any) -> Settings:
    """Fresh Settings from .env + DB overrides. Safe to call on every UI rerun."""
    return apply_db_overrides(Settings(), repo)


def write_env_value(key: str, value: str, env_path: Path | None = None) -> None:
    """Write a single secret/setting to .env. The value is never logged."""
    if key not in ENV_WRITABLE_KEYS:
        raise KeyError(f"Ключ {key!r} не разрешён для записи в .env")
    text = str(value or "").strip()
    if "\n" in text or "\r" in text:
        raise ValueError("Значение не должно содержать перевод строки")
    path = Path(env_path or resolve_env_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text("", encoding="utf-8")
    try:
        from dotenv import set_key

        set_key(str(path), key, text, quote_mode="never")
    except Exception:
        # Fallback: rewrite the file deterministically.
        lines = path.read_text(encoding="utf-8").splitlines()
        out: list[str] = []
        found = False
        for line in lines:
            if line.strip().startswith(f"{key}="):
                out.append(f"{key}={text}")
                found = True
            else:
                out.append(line)
        if not found:
            out.append(f"{key}={text}")
        path.write_text("\n".join(out) + "\n", encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        pass


def clear_settings_cache_safe() -> None:
    clear_settings_cache()
