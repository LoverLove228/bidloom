"""Bidloom — Streamlit control panel (v2).

Run:  streamlit run app.py

The panel reads/writes the local SQLite database, runs searches in a background
thread (Start/Stop), edits source configuration, AI settings and lets the user
review, filter and reply to real public leads. Messages are NEVER sent
automatically: replies are drafts copied by the user.
"""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import time
from datetime import UTC, datetime, time as dt_time, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from bidloom.ai.feedback import FeedbackLearner
from bidloom.ai.qwen import QwenClient, QwenError
from bidloom.analytics import Analytics
from bidloom.config import (
    ENV_WRITABLE_KEYS,
    Settings,
    get_settings,
    live_settings,
    save_config_overrides,
    write_env_value,
)
from bidloom.contact_policy import evaluate_contact
from bidloom.db import Database
from bidloom.jobs import SearchJobManager
from bidloom.models import (
    CONTACT_STATUS_ICONS,
    CONTACT_STATUS_LABELS,
    COUNTRY_LABELS,
    FEEDBACK_LABELS,
    LEAD_TYPE_ICONS,
    LEAD_TYPE_LABELS,
    REPLY_STYLE_LABELS,
    SCORE_TIER_ICONS,
    SCORE_TIER_LABELS,
    SERVICE_LABELS,
    UNKNOWN_COUNTRY,
    ContactStatus,
    FeedbackKind,
    LeadCard,
    LeadFilters,
    LeadStatus,
    LeadType,
    ReplyStyle,
    ServiceCategory,
)
from bidloom.notifier import (
    TelegramNotifier,
    get_notify_config,
    save_notify_config,
)
from bidloom.pipeline import CollectionPipeline
from bidloom.scheduler import SchedulerService
from bidloom.services import prepare_reply_variants, regenerate_reply
from bidloom.source_config import SourceConfigError, SourceConfigStore
from bidloom.source_policy import (
    CATEGORY_ICONS,
    CATEGORY_LABELS,
    MAIN_CATEGORIES,
    is_main_source,
    main_source_keys,
    source_info,
)
from bidloom.sources.registry import ADAPTER_ORDER, build_all_adapters
from bidloom.telegram.discovery import (
    candidates_from_catalogs,
    candidates_from_saved_messages,
    candidates_from_text,
    candidates_from_web,
    default_catalog_urls,
    default_web_queries,
    merge_candidates,
)
from bidloom.telegram.links import parse_telegram_link
from bidloom.telegram.monitor import TelegramMonitorJob
from bidloom.telegram.service import TelegramService
from bidloom.telegram.store import (
    TelegramSourceError,
    TelegramSourceStore,
    add_keyword,
    ensure_default_keywords,
    list_keywords,
    remove_keyword,
    restore_default_keywords,
    set_keyword_enabled,
)
from bidloom.utils import format_budget, truncate, utcnow

_PAGE_ICON_PATH = Path(__file__).resolve().parent / "assets" / "bidloom_256.png"
st.set_page_config(
    page_title="Bidloom",
    page_icon=str(_PAGE_ICON_PATH) if _PAGE_ICON_PATH.exists() else "🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGE_SIZE = 6
BEST_MIN_SCORE = 75.0
FEEDBACK_KEYS = list(FEEDBACK_LABELS.keys())

NAV: list[tuple[str, str, str]] = [
    ("dashboard", "🏠", "Главная панель"),
    ("best_direct", "🎯", "Лучшие прямые заказы"),
    ("today", "🆕", "Новые заказы сегодня"),
    ("budget", "💰", "Заказы с бюджетом"),
    ("telegram", "✈️", "Telegram-заказы"),
    ("ru", "📘", "Русскоязычные"),
    ("en", "📗", "Англоязычные"),
    ("budget_rub", "₽", "Заказы в рублях"),
    ("budget_usd", "$", "В долларах"),
    ("no_budget", "💸", "Без указанного бюджета"),
    ("favorites", "❤️", "Избранное"),
    ("history", "🕘", "История"),
    ("no_contact", "🚫", "Нет прямого контакта"),
    ("old", "📦", "Старые публикации"),
    ("sources_diag", "🩺", "Диагностика источников"),
    ("stats", "📊", "Статистика"),
    ("telegram_sources", "📡", "Telegram-источники"),
    ("all", "🗂", "Все найденные лиды"),
    ("best", "⭐", "Лучшие лиды"),
    ("other", "🌐", "Другие источники"),
    ("search", "🔎", "Поиск"),
    ("filters", "🎛", "Фильтры"),
    ("replies", "🤖", "AI-ответы"),
    ("sources_settings", "🔌", "Настройки источников"),
    ("ai_settings", "🧠", "Настройки AI"),
    ("errors", "⚠️", "Журнал ошибок"),
    ("database", "🗄", "Управление БД"),
]
NAV_LABELS = {key: f"{icon} {label}" for key, icon, label in NAV}
NAV_HEADINGS = {key: label for key, _, label in NAV}
NAV_ICONS = {key: icon for key, icon, _ in NAV}
NAV_COUNT_KEYS = {
    "best_direct": "best_direct", "today": "today", "budget": "budget", "telegram": "telegram",
    "ru": "ru", "en": "en", "budget_rub": "budget_rub", "budget_usd": "budget_usd",
    "no_budget": "no_budget", "favorites": "favorites", "no_contact": "no_contact", "old": "old",
    "telegram_sources": "telegram_sources", "all": "all_leads", "best": "best", "other": "other",
    "replies": "replies",
}

STATUS_LABELS = {
    "ok": ("🟢", "работает"), "partial": ("🟡", "частично"), "unavailable": ("🔴", "недоступен"),
    "skipped": ("⚪", "пропущен"), "disabled": ("⚫", "выключен"), "error": ("🔴", "ошибка"),
}
LEAD_STATUS_LABELS = {
    LeadStatus.NEW.value: "Новый", LeadStatus.PROCESSED.value: "Обработан",
    LeadStatus.ARCHIVED.value: "В архиве", LeadStatus.HIDDEN.value: "Скрыт",
    LeadStatus.EXCLUDED.value: "Исключён",
}
LANGUAGE_LABELS = {"ru": "Русский", "en": "English", "other": "Другой язык"}
LANGUAGE_FILTER_OPTIONS = {"Русский": "ru", "English": "en"}
CONTACT_FILTER_LABELS = {
    "any": "Любой (только с прямым контактом)",
    "direct": "Прямой контакт: Telegram / профиль / email / форма / ответ",
    "email": "Только публичный email",
    "form": "Только публичная форма связи",
    "reply": "Только ответ под публикацией",
    "none": "Нет прямого контакта",
}
BUDGET_FILTER_LABELS = {
    "any": "Любой",
    "stated": "💰 Есть бюджет (₽ или $)",
    "not_stated": "Без указанного бюджета",
    "under_10k": "до 10 000 ₽", "10k_50k": "10 000 – 50 000 ₽",
    "50k_150k": "50 000 – 150 000 ₽", "over_150k": "от 150 000 ₽",
}
SORT_LABELS = {
    "score": "Самые перспективные (по оценке)",
    "published": "Самые свежие (по дате публикации)",
    "date": "Недавно найденные системой",
    "budget": "С самым высоким бюджетом (₽, затем $, без пересчёта)",
    "contact": "С возможностью прямого контакта",
    "intent": "По вероятности коммерческого заказа",
}
TG_STATUS_LABELS = {
    "new": ("⚪", "не проверялся"), "ok": ("🟢", "доступен"),
    "error": ("🔴", "ошибка"), "no_access": ("🔒", "нет доступа"),
    "flood_wait": ("⏳", "FloodWait — пауза"), "unknown": ("⚪", "неизвестно"),
}
DATE_PERIODS = {"all": "За всё время", "1": "За 24 часа", "3": "За 3 дня", "7": "За 7 дней", "14": "За 14 дней", "30": "За 30 дней", "90": "За 90 дней", "custom": "Произвольный период"}
TG_LIST_PERIODS = {"За 24 часа": 1, "За 3 дня": 3, "За 7 дней": 7, "За 14 дней": 14, "За 30 дней": 30, "За всё время": None}
URGENCY_LABELS = {"high": "Срочно", "medium": "Средняя срочность", "low": "Не срочно", "unknown": "Не указана"}
QUALITY_VERDICT_ICONS = {"recommended": "🟢", "review": "🟡", "weak": "🟠", "unsuitable": "🔴"}

CSS = """
<style>
:root { --lh-bg:#080d19; --lh-panel:#101a2e; --lh-border:rgba(86,160,255,.17); --lh-text:#e8f0fb; --lh-muted:#8ea3c2; --lh-cyan:#22d3ee; --lh-violet:#a78bfa; --lh-green:#34d399; --lh-amber:#fbbf24; --lh-red:#fb7185; }
.stApp { background: radial-gradient(1100px 520px at 8% -8%, #123a55 0%, transparent 55%), radial-gradient(900px 480px at 96% 0%, #2a1d5c 0%, transparent 55%), #080d19; color: var(--lh-text); }
.block-container { padding: 1.1rem 2rem 3rem !important; max-width: 1480px; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #0b1325 0%, #080d19 100%); border-right: 1px solid var(--lh-border); }
section[data-testid="stSidebar"] .block-container { padding-top: 1rem; }
h1,h2,h3,h4 { color: #f2f7ff !important; letter-spacing: -.01em; }
p, li, label, span { color: var(--lh-text); }
a { color: #67e8f9; }
.lh-hero { display:flex; justify-content:space-between; gap:20px; align-items:center; padding: 20px 24px; margin-bottom: 16px; border: 1px solid var(--lh-border); border-radius: 22px; background: linear-gradient(120deg, rgba(18,37,64,.92) 0%, rgba(25,24,58,.88) 55%, rgba(12,35,50,.9) 100%); box-shadow: 0 18px 50px rgba(0,0,0,.32); }
.lh-brand { display:flex; align-items:center; gap:16px; }
.lh-mark { width:54px; height:54px; border-radius:16px; display:flex; align-items:center; justify-content:center; font-weight:900; font-size:1.2rem; color:#03121c; background: linear-gradient(135deg, #22d3ee, #a78bfa); box-shadow: 0 0 28px rgba(34,211,238,.38); }
.lh-hero h1 { margin:0; padding:0; font-size:1.7rem; line-height:1.1; }
.lh-hero .sub { color: var(--lh-muted); font-size:.88rem; margin-top:4px; }
.lh-chips { display:flex; flex-wrap:wrap; gap:8px; justify-content:flex-end; }
.lh-chip { padding:7px 12px; border-radius:999px; border:1px solid var(--lh-border); background:rgba(8,13,25,.55); font-size:.8rem; color:#dbeafe; white-space:nowrap; }
.lh-section-head { margin: 4px 0 14px; }
.lh-section-head h2 { margin:0 0 4px; padding:0; font-size:1.42rem; }
.lh-section-head .desc { color: var(--lh-muted); font-size:.88rem; line-height:1.45; }
div[data-testid="stVerticalBlockBorderWrapper"],
div[data-testid="stLayoutWrapper"] > div[data-testid="stVerticalBlock"] { background: linear-gradient(180deg, rgba(17,27,49,.93), rgba(11,18,34,.94)) !important; border: 1px solid var(--lh-border) !important; border-radius: 18px !important; padding: 15px 17px 11px !important; margin-bottom: 11px; box-shadow: 0 12px 30px rgba(0,0,0,.2); }
div[data-testid="stLayoutWrapper"] > div[data-testid="stVerticalBlock"] > div[data-testid="stElementContainer"] { padding-left: 0; padding-right: 0; }
.lh-head { display:flex; gap:14px; align-items:flex-start; }
.lh-score { flex:0 0 58px; width:58px; height:58px; border-radius:50%; display:flex; flex-direction:column; align-items:center; justify-content:center; font-weight:800; font-size:1.1rem; line-height:1; border:2px solid; }
.lh-score small { font-size:.52rem; font-weight:600; opacity:.85; margin-top:3px; letter-spacing:.05em; text-transform:uppercase; }
.lh-score.excellent { color:#3b1d00; background: linear-gradient(135deg,#fde68a,#f59e0b); border-color:#fcd34d; box-shadow:0 0 24px rgba(245,158,11,.4); }
.lh-score.hot { color:#052e23; background: linear-gradient(135deg,#34d399,#22d3ee); border-color:#6ee7b7; box-shadow:0 0 22px rgba(52,211,153,.32); }
.lh-score.warm { color:#3b2503; background: linear-gradient(135deg,#fbbf24,#fb923c); border-color:#fcd34d; }
.lh-score.cold { color:#e2ecfb; background: rgba(71,85,105,.55); border-color:#64748b; }
.lh-score.non { color:#94a3b8; background: rgba(30,41,59,.6); border-color:#334155; font-size:.9rem; }
.lh-headline { flex:1; min-width:0; }
.lh-badges { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:5px; }
.lh-badge { display:inline-flex; align-items:center; gap:4px; padding:3px 8px; border-radius:999px; font-size:.7rem; font-weight:650; border:1px solid rgba(148,163,184,.22); background:rgba(30,41,59,.65); color:#dbeafe; white-space:nowrap; }
.lh-badge.src { background:rgba(34,211,238,.11); border-color:rgba(34,211,238,.3); color:#a5f3fc; }
.lh-badge.service { background:rgba(167,139,250,.13); border-color:rgba(167,139,250,.32); color:#ddd6fe; }
.lh-badge.budget { background:rgba(52,211,153,.12); border-color:rgba(52,211,153,.34); color:#a7f3d0; }
.lh-badge.urgent { background:rgba(251,113,133,.14); border-color:rgba(251,113,133,.36); color:#fecdd3; }
.lh-badge.excellent { background:rgba(245,158,11,.18); border-color:rgba(251,191,36,.45); color:#fde68a; }
.lh-badge.high { background:rgba(52,211,153,.13); border-color:rgba(52,211,153,.34); color:#a7f3d0; }
.lh-badge.medium { background:rgba(251,191,36,.11); border-color:rgba(251,191,36,.3); color:#fde68a; }
.lh-badge.type-order { background:rgba(52,211,153,.13); border-color:rgba(52,211,153,.34); color:#a7f3d0; }
.lh-badge.type-bad { background:rgba(148,163,184,.12); border-color:rgba(148,163,184,.25); color:#cbd5e1; }
.lh-badge.type-warn { background:rgba(251,191,36,.11); border-color:rgba(251,191,36,.3); color:#fde68a; }
.lh-badge.warn { background:rgba(251,191,36,.12); border-color:rgba(251,191,36,.34); color:#fde68a; }
.lh-badge.ok { background:rgba(52,211,153,.12); border-color:rgba(52,211,153,.34); color:#a7f3d0; }
.lh-badge.soft { color:#94a3b8; }
.lh-title { font-size:1.05rem; font-weight:750; line-height:1.34; color:#f3f8ff; margin:2px 0 4px; overflow-wrap:anywhere; }
.lh-meta { color:var(--lh-muted); font-size:.76rem; display:flex; flex-wrap:wrap; gap:5px 13px; }
.lh-summary { margin:11px 0 9px; color:#d7e3f4; font-size:.92rem; line-height:1.55; overflow-wrap:anywhere; }
.lh-tg-text { white-space:pre-wrap; background:rgba(7,12,24,.6); border:1px solid rgba(86,160,255,.2); border-left:3px solid var(--lh-cyan); border-radius:12px; padding:12px 14px; margin:2px 0 11px; color:#e6eefb; font-size:.93rem; line-height:1.6; overflow-wrap:anywhere; }
.lh-grid { display:grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap:10px; margin: 8px 0 11px; }
.lh-cell { background:rgba(7,12,24,.55); border:1px solid rgba(148,163,184,.13); border-radius:13px; padding:10px 12px; min-width:0; }
.lh-cell-label { color:var(--lh-muted); font-size:.68rem; text-transform:uppercase; letter-spacing:.06em; margin-bottom:5px; font-weight:700; }
.lh-cell-value { color:#e8f0fb; font-size:.84rem; line-height:1.5; overflow-wrap:anywhere; }
.lh-cell-value strong { color:#fff; }
.lh-evidence { color:#93a8c6; font-size:.71rem; margin-top:4px; line-height:1.4; }
.lh-contact-link { display:block; margin-top:4px; color:#67e8f9; text-decoration:none; font-size:.8rem; overflow-wrap:anywhere; }
.lh-contact-link:hover { text-decoration:underline; }
.lh-contact-status { font-weight:750; color:#a7f3d0; margin-bottom:3px; }
.lh-two { display:grid; grid-template-columns: 1fr 1fr; gap:10px; margin: 4px 0 8px; }
.lh-facts, .lh-assume { border-radius:13px; padding:10px 14px; border:1px solid; }
.lh-facts { background:rgba(52,211,153,.055); border-color:rgba(52,211,153,.22); }
.lh-assume { background:rgba(167,139,250,.06); border-color:rgba(167,139,250,.24); }
.lh-box-title { font-size:.69rem; font-weight:800; letter-spacing:.06em; text-transform:uppercase; margin-bottom:6px; }
.lh-facts .lh-box-title { color:#6ee7b7; }
.lh-assume .lh-box-title { color:#c4b5fd; }
.lh-facts ul, .lh-assume ul { margin:0; padding-left:18px; }
.lh-facts li, .lh-assume li { font-size:.8rem; line-height:1.48; margin-bottom:3px; color:#d5e1f2; }
.lh-flags { margin:6px 0 2px; padding:9px 12px; border-radius:12px; background:rgba(251,113,133,.08); border:1px solid rgba(251,113,133,.27); color:#fecdd3; font-size:.79rem; line-height:1.45; }
.lh-section-label { margin: 10px 0 6px; color:#dbeafe; font-weight:700; font-size:.84rem; }
.lh-muted, .lh-note { color:var(--lh-muted); font-size:.76rem; }
.lh-empty { text-align:center; padding: 40px 24px; border:1px dashed rgba(86,160,255,.28); border-radius:20px; background:rgba(13,22,40,.55); margin-top:8px; }
.lh-empty .ico { font-size:2.3rem; margin-bottom:8px; }
.lh-empty h3 { margin:0 0 8px; padding:0; font-size:1.15rem; }
.lh-empty p { color:var(--lh-muted); max-width:680px; margin:0 auto; font-size:.9rem; line-height:1.55; }
.stat-grid { display:grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap:10px; margin: 4px 0 16px; }
.stat-card { background: linear-gradient(160deg, rgba(19,31,55,.95), rgba(11,18,34,.95)); border:1px solid var(--lh-border); border-radius:16px; padding:13px 14px; }
.stat-label { color:var(--lh-muted); font-size:.69rem; text-transform:uppercase; letter-spacing:.055em; font-weight:700; }
.stat-value { font-size:1.6rem; font-weight:820; margin-top:5px; color:#f4f9ff; line-height:1.1; }
.stat-sub { color:var(--lh-muted); font-size:.72rem; margin-top:5px; line-height:1.35; }
.lh-panel-title { font-size:.98rem; font-weight:750; margin: 8px 0 8px; color:#e8f0fb; }
.funnel-grid { display:grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap:10px; margin-bottom:12px; }
.funnel-card { background:rgba(9,15,29,.65); border:1px solid var(--lh-border); border-radius:14px; padding:12px 14px; }
.funnel-card .n { font-size:1.4rem; font-weight:800; color:#f1f7ff; }
.funnel-card .p { font-size:.74rem; color:#67e8f9; margin-top:2px; }
.funnel-card .l { font-size:.74rem; color:var(--lh-muted); margin-top:4px; }
.lh-source-item { padding:6px 0; border-bottom:1px solid rgba(148,163,184,.1); font-size:.79rem; }
.lh-source-item .name { font-weight:700; color:#e2ecfb; }
.lh-source-item .state { color:var(--lh-muted); font-size:.72rem; margin-top:2px; line-height:1.35; }
.lh-side-brand { display:flex; align-items:center; gap:10px; margin-bottom:8px; }
.lh-side-brand .lh-mark { width:38px; height:38px; border-radius:12px; font-size:.95rem; }
.lh-side-brand b { font-size:1rem; display:block; line-height:1.1; }
.lh-side-brand span { color:var(--lh-muted); font-size:.7rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] label { padding:2px 6px; border-radius:9px; }
section[data-testid="stSidebar"] div[role="radiogroup"] label p { font-size:.82rem !important; line-height:1.28; }
section[data-testid="stSidebar"] pre, section[data-testid="stSidebar"] code { white-space:pre-wrap !important; overflow-wrap:anywhere !important; word-break:break-word; font-size:.72rem !important; }
.stButton > button, .stLinkButton > a { border-radius: 10px !important; font-weight: 650 !important; }
.stButton > button[kind="primary"], .stLinkButton > a[kind="primary"] { background: linear-gradient(120deg,#0891b2,#7c3aed) !important; border: 0 !important; color: white !important; }
.stTextArea textarea, .stTextInput input { background: rgba(7,12,24,.72) !important; color:#e6eefb !important; border-color: rgba(86,160,255,.22) !important; }
div[data-testid="stExpander"] { border:1px solid rgba(86,160,255,.14) !important; border-radius:12px !important; background:rgba(8,13,25,.32); }
div[data-testid="stExpander"] summary { font-size:.83rem; color:#cbd5e1; }
@media (max-width: 1100px) { .stat-grid { grid-template-columns: repeat(3, minmax(0,1fr)); } .lh-grid { grid-template-columns: 1fr; } .funnel-grid { grid-template-columns: repeat(2, minmax(0,1fr)); } }
@media (max-width: 760px) { .lh-hero { flex-direction:column; align-items:flex-start; } .lh-chips { justify-content:flex-start; } .lh-two { grid-template-columns: 1fr; } .stat-grid { grid-template-columns: repeat(2, minmax(0,1fr)); } }
</style>
"""


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


def safe_href(url: str | None) -> str:
    url = (url or "").strip()
    if url.startswith(("http://", "https://", "mailto:")):
        return html.escape(url, quote=True)
    return "#"


def is_http_url(url: str | None) -> bool:
    return bool(url and (url or "").strip().startswith(("http://", "https://")))


def format_dt(value: datetime | None, *, fallback: str = "—") -> str:
    if value is None:
        return fallback
    try:
        return value.astimezone().strftime("%d.%m.%Y %H:%M")
    except Exception:
        return fallback


def format_dt_short(value: datetime | None) -> str:
    if value is None:
        return "—"
    try:
        return value.astimezone().strftime("%d.%m %H:%M")
    except Exception:
        return "—"


def parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def parse_local_date(value: str | None) -> str:
    return format_dt(parse_iso(value), fallback=value or "—")


def quality_caption(quality: Any) -> str:
    """Human-readable Telegram source quality summary (never invents data)."""
    if not isinstance(quality, dict):
        return ""
    verdict = str(quality.get("verdict") or "")
    icon = QUALITY_VERDICT_ICONS.get(verdict, "⚪")
    try:
        score = float(quality.get("score") or 0.0)
    except (TypeError, ValueError):
        score = 0.0
    label = quality.get("verdict_label") or verdict or "—"
    checked = int(quality.get("messages_checked") or 0)
    relevant = int(quality.get("relevant") or 0)
    parts = [f"{icon} Качество источника: {label} ({score:.0f}/100)", f"релевантных: {relevant} из {checked}"]
    audience = quality.get("audience")
    if audience is not None:
        parts.append(f"аудитория: {audience}")
    text = " · ".join(parts)
    reasons = quality.get("reasons") or []
    if reasons:
        text += " · " + "; ".join(str(r) for r in reasons[:3])
    return text


def _add_block_reason(check: dict[str, Any]) -> str:
    if check.get("can_add"):
        return ""
    if not check.get("accessible"):
        return str(check.get("error") or "беседа недоступна аккаунту")
    if not check.get("readable"):
        return "чтение сообщений недоступно"
    if check.get("already_added"):
        return "беседа уже есть в списке источников"
    quality = check.get("quality") or {}
    if isinstance(quality, dict) and quality.get("verdict") == "unsuitable":
        reasons = "; ".join(str(r) for r in (quality.get("reasons") or [])[:2])
        return "источник не подходит по качеству" + (f": {reasons}" if reasons else "")
    return str(check.get("error") or "недостаточно данных для добавления")


def score_css(card: LeadCard) -> str:
    if not card.is_commercial:
        return "non"
    if card.score >= 90:
        return "excellent"
    if card.score >= 75:
        return "hot"
    if card.score >= 50:
        return "warm"
    return "cold"


def source_icon(source: str) -> str:
    return {
        "telegram": "✈️", "reddit": "👽", "github": "🐙", "hackernews": "🟠",
        "rss": "📰",
    }.get(source, "📡")


def language_label(language: str | None) -> str:
    return LANGUAGE_LABELS.get((language or "").lower(), "Не определён")


def country_label(code: str | None) -> str:
    if not code or code == UNKNOWN_COUNTRY:
        return "Не определена"
    return COUNTRY_LABELS.get(code, code)


def set_flash(kind: str, text: str) -> None:
    st.session_state["lh_flash"] = {"kind": kind, "text": text}


def show_flash() -> None:
    flash = st.session_state.pop("lh_flash", None)
    if not flash:
        return
    fn = {"success": st.success, "error": st.error, "warning": st.warning, "info": st.info}.get(flash.get("kind"), st.info)
    fn(flash.get("text", ""))


def log_event(repo: Database, kind: str, message: str, *, level: str = "info", lead_id: int | None = None, meta: dict[str, Any] | None = None) -> None:
    try:
        repo.add_event(kind, message, level=level, lead_id=lead_id, meta=meta)
    except Exception:
        pass


def get_learner(settings: Settings, repo: Database) -> FeedbackLearner:
    return FeedbackLearner(
        repo, min_samples=settings.feedback_min_feature_samples,
        max_adjustment=settings.feedback_max_adjustment, enabled=settings.feedback_learning_enabled,
    )


@st.cache_resource
def get_job_manager() -> SearchJobManager:
    """One background job manager per Streamlit process; survives reruns."""
    base = get_settings()
    base.ensure_dirs()
    return SearchJobManager(Database(base.resolved_db_path))


@st.cache_resource
def get_telegram_monitor() -> TelegramMonitorJob:
    """One background Telegram monitor per Streamlit process; survives reruns."""
    base = get_settings()
    base.ensure_dirs()
    return TelegramMonitorJob(Database(base.resolved_db_path))


def copy_button(text: str, key: str, label: str = "📋 Скопировать") -> None:
    uid = "copy_" + hashlib.sha1((key + text[:60]).encode("utf-8")).hexdigest()[:14]
    payload = json.dumps(text, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    label_js = json.dumps(label, ensure_ascii=False)
    copied_js = json.dumps("✅ Скопировано", ensure_ascii=False)
    markup = f"""
    <style>
      html, body {{ margin:0; padding:0; background:transparent; font-family:'Source Sans Pro',system-ui,sans-serif; }}
      button {{ width:100%; height:40px; border-radius:10px; border:1px solid rgba(86,160,255,.28); background:rgba(15,25,45,.85);
                color:#e6eefb; font-weight:650; font-size:.84rem; cursor:pointer; transition:all .15s ease; padding:0 6px;
                white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
      button:hover {{ border-color:#22d3ee; background:rgba(34,211,238,.12); }}
      button.done {{ border-color:#34d399; color:#a7f3d0; background:rgba(52,211,153,.12); }}
    </style>
    <button id="{uid}" type="button" title="{esc(label)}">{esc(label)}</button>
    <script>
      const btn = document.getElementById({json.dumps(uid)});
      const text = {payload};
      const idle = {label_js};
      const done = {copied_js};
      async function doCopy() {{
        let ok = false;
        try {{ if (navigator.clipboard && window.isSecureContext) {{ await navigator.clipboard.writeText(text); ok = true; }} }} catch (e) {{ ok = false; }}
        if (!ok) {{
          const ta = document.createElement('textarea'); ta.value = text; ta.style.position='fixed'; ta.style.opacity='0';
          document.body.appendChild(ta); ta.focus(); ta.select();
          try {{ ok = document.execCommand('copy'); }} catch (e) {{ ok = false; }}
          document.body.removeChild(ta);
        }}
        btn.textContent = ok ? done : '⚠️ Не удалось';
        btn.classList.toggle('done', ok);
        setTimeout(() => {{ btn.textContent = idle; btn.classList.remove('done'); }}, 1800);
      }}
      btn.addEventListener('click', doCopy);
    </script>
    """
    st.iframe(markup, height=42, width="stretch")


def copy_disabled(label: str, key: str) -> None:
    st.button(label, key=key, disabled=True, width="stretch", help="Публичный контакт в исходных данных не найден")


def hero(counts: dict[str, int], stats: dict[str, Any], job_status: dict[str, Any]) -> None:
    chips = [
        f"🔥 {counts.get('new', 0)} новых заказов",
        f"⭐ {stats.get('strong_leads', 0)} сильных (≥75)",
        f"🤖 {counts.get('replies', 0)} AI-ответов",
        ("⏳ Идёт поиск" if job_status.get("running") else "🔒 Без автоотправки"),
    ]
    st.html(
        f"""
        <div class="lh-hero">
          <div class="lh-brand">
            <div class="lh-mark">B</div>
            <div>
              <h1>Bidloom</h1>
              <div class="sub">Поиск реальных заказчиков и оплачиваемых задач · локальная панель управления</div>
            </div>
          </div>
          <div class="lh-chips">{''.join(f'<span class="lh-chip">{esc(c)}</span>' for c in chips)}</div>
        </div>
        """
    )


def empty_state(icon: str, title: str, text: str) -> None:
    st.html(f'<div class="lh-empty"><div class="ico">{icon}</div><h3>{esc(title)}</h3><p>{text}</p></div>')


def section_head(view: str, subtitle: str) -> None:
    st.html(f'<div class="lh-section-head"><h2>{esc(NAV_ICONS.get(view, ""))} {esc(NAV_HEADINGS.get(view, view))}</h2><div class="desc">{esc(subtitle)}</div></div>')


def panel_title(text: str) -> None:
    st.html(f'<div class="lh-panel-title">{esc(text)}</div>')


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def start_search(repo: Database, settings: Settings, *, source_keys: list[str] | None = None) -> None:
    manager = get_job_manager()
    ok, message = manager.start(source_keys=source_keys, notify=True)
    set_flash("success" if ok else "warning", message)
    st.rerun()


def stop_search(repo: Database, settings: Settings) -> None:
    manager = get_job_manager()
    ok, message = manager.request_stop()
    set_flash("warning" if ok else "info", message)
    st.rerun()


def render_sidebar(settings: Settings, repo: Database, counts: dict[str, int], stats: dict[str, Any], error_count: int) -> str:
    manager = get_job_manager()
    job_status = manager.status()
    running = bool(job_status.get("running"))
    adapters = build_all_adapters(settings)
    states = {row["source"]: row for row in repo.source_states()}
    with st.sidebar:
        st.html(
            """
            <div class="lh-side-brand">
              <div class="lh-mark">B</div>
              <div><b>Bidloom</b><span>панель управления</span></div>
            </div>
            """
        )
        options = [key for key, _, _ in NAV]

        def fmt(key: str) -> str:
            count_key = NAV_COUNT_KEYS.get(key)
            if count_key:
                return f"{NAV_LABELS[key]}  ·  {counts.get(count_key, 0)}"
            if key == "errors" and error_count:
                return f"{NAV_LABELS[key]}  ·  {error_count}"
            return NAV_LABELS[key]

        view = st.radio("Навигация", options, format_func=fmt, key="lh_nav_view", label_visibility="collapsed")
        st.markdown("---")

        if st.button("🚀 Начать поиск", type="primary", disabled=running, width="stretch", key="lh_btn_start_side"):
            start_search(repo, settings)
        if st.button("⏹ Остановить поиск", disabled=not running, width="stretch", key="lh_btn_stop_side"):
            stop_search(repo, settings)
        if st.button("🔄 Обновить результаты", width="stretch", key="lh_btn_refresh_side"):
            st.rerun()

        if running:
            st.caption("⏳ " + truncate(job_status.get("message") or "Поиск выполняется…", 150))
        elif job_status.get("status") in {"finished", "cancelled", "error", "interrupted"}:
            icon = {"finished": "✅", "cancelled": "⏹", "error": "❌", "interrupted": "⚠️"}.get(job_status["status"], "ℹ️")
            status_ru = {"finished": "завершён", "cancelled": "остановлен", "error": "ошибка", "interrupted": "прерван"}.get(job_status["status"], job_status["status"])
            st.caption(f"{icon} Последний поиск: {status_ru} · {format_dt_short(job_status.get('finished_at'))}")

        # Scheduler controls
        scheduler = SchedulerService(settings, repo)
        sched = scheduler.status()
        with st.expander("⏱ Автопоиск по расписанию", expanded=False):
            dot = "🟢" if sched["running"] else "⚪"
            state_text = "планировщик работает" if sched["running"] else "планировщик не запущен"
            next_text = format_dt_short(sched["next_run_at"]) if sched["running"] else "—"
            st.html(
                f'<div class="lh-source-item"><span class="name">{dot} {esc(state_text)}</span>'
                f'<div class="state">Следующий запуск: {esc(next_text)} · интервал {sched["interval_minutes"]} мин.</div></div>'
            )
            interval = st.number_input(
                "Интервал поиска, минут", min_value=int(settings.scheduler_min_interval_minutes),
                max_value=7 * 24 * 60, value=int(sched["interval_minutes"]), step=5, key="lh_interval_input",
            )
            if st.button("💾 Сохранить интервал", width="stretch", key="lh_save_interval"):
                saved = scheduler.set_interval(int(interval))
                log_event(repo, "settings", f"Интервал планировщика изменён: {saved} мин.")
                set_flash("success", f"Интервал сохранён: {saved} мин. Запущенный планировщик применит его в течение ~15 секунд.")
                st.rerun()
            if not sched["running"]:
                st.code("python -m bidloom.cli run-scheduler --run-now", language="bash")
                st.caption("Запустите в отдельном терминале — поиск будет идти по расписанию и переживёт перезапуск.")
            else:
                age = sched.get("heartbeat_age_seconds")
                if age is not None:
                    st.caption(f"Пульс планировщика: {age:.0f} с назад.")

        with st.expander("📡 Источники и их состояние", expanded=False):
            for key in ADAPTER_ORDER:
                adapter = adapters[key]
                info = source_info(key)
                row = states.get(key)
                main_source = is_main_source(key)
                if not main_source:
                    icon, label = "⛔", "исключён из основного поиска"
                    detail = f"{info['icon']} {esc(info['category_label'])} · {esc(truncate(info['notes'], 170))}"
                elif not adapter.is_enabled():
                    icon, label = STATUS_LABELS["disabled"]
                    detail = "Выключен в настройках источников"
                elif row:
                    icon, label = STATUS_LABELS.get(row.get("last_status") or "", ("⚪", row.get("last_status") or "—"))
                    detail = f"получено {row.get('last_fetched', 0)} · новых {row.get('last_new_posts', 0)} · заказов {row.get('last_new_leads', 0)} · {format_dt_short(parse_iso(row.get('last_run_at')))}"
                    if row.get("last_message"):
                        detail += f"<br>{esc(truncate(row['last_message'], 170))}"
                else:
                    icon, label = "⚪", "ещё не запускался"
                    detail = "Нет данных о запуске"
                if main_source:
                    detail = f"{info['icon']} {esc(info['category_label'])} · {detail}"
                st.html(
                    f'<div class="lh-source-item"><span class="name">{source_icon(key)} {esc(adapter.label)}</span> '
                    f'<span class="lh-muted">— {icon} {esc(label)}</span><div class="state">{detail}</div></div>'
                )
            st.caption("Источник считается работающим только после реального получения публикаций. В основном поиске участвуют только основные источники без рейтинга и платных откликов.")
        st.caption("Ответы — черновики. Система не отправляет сообщения авторам. Секреты хранятся в .env.")
    return view


# ---------------------------------------------------------------------------
# Lead card
# ---------------------------------------------------------------------------

def lead_type_badge(card: LeadCard) -> str:
    lt = card.lead_type or LeadType.UNKNOWN.value
    icon = LEAD_TYPE_ICONS.get(lt, "❔")
    label = LEAD_TYPE_LABELS.get(lt, lt)
    cls = "type-order" if lt == LeadType.ORDER.value else ("type-warn" if lt in {LeadType.VACANCY.value, LeadType.COLLABORATION.value, LeadType.CLOSED.value} else "type-bad")
    return f'<span class="lh-badge {cls}">{icon} {esc(label)}</span>'


def build_badges(card: LeadCard) -> str:
    badges: list[str] = [lead_type_badge(card)]
    if card.is_commercial:
        tier = card.score_tier
        badges.append(f'<span class="lh-badge {esc(tier if tier in {"excellent", "high", "medium"} else "soft")}">{SCORE_TIER_ICONS.get(tier, "")} {esc(SCORE_TIER_LABELS.get(tier, ""))}</span>')
    info = source_info(card.source)
    contact_badge = "ok" if card.direct_contact else "warn"
    badges.extend([
        f'<span class="lh-badge src">{source_icon(card.source)} {esc(card.source_label)}</span>',
        f'<span class="lh-badge {contact_badge}">{info["icon"]} {esc(info["category_label"])} · {"прямой контакт" if card.direct_contact else "нет прямого контакта"}</span>',
        f'<span class="lh-badge service">🛠 {esc(card.recommended_service or card.service_label or "Без категории")}</span>',
    ])
    if card.budget_stated and (card.budget_min is not None or card.budget_max is not None):
        badges.append(f'<span class="lh-badge budget">💰 {esc(format_budget(card.budget_min, card.budget_max, card.budget_currency))}</span>')
    if card.urgency == "high":
        badges.append('<span class="lh-badge urgent">⚡ Срочно</span>')
    elif card.urgency == "medium":
        badges.append('<span class="lh-badge soft">⏱ Средняя срочность</span>')
    if card.is_order_listing and card.is_commercial:
        badges.append('<span class="lh-badge soft">📋 Заказ площадки</span>')
    if card.analyzer.startswith("qwen"):
        badges.append(f'<span class="lh-badge service">🤖 {esc(truncate(card.analyzer, 22))}</span>')
    if card.is_commercial and card.feasibility_score < 0.35:
        badges.append('<span class="lh-badge warn">🧩 Низкая выполнимость</span>')
    if card.status == "processed":
        badges.append('<span class="lh-badge ok">✅ Обработан</span>')
    if card.status == "archived":
        badges.append('<span class="lh-badge soft">🗄 Архив</span>')
    if card.status == "hidden":
        badges.append('<span class="lh-badge soft">🙈 Скрыт</span>')
    if card.is_favorite:
        badges.append('<span class="lh-badge warn">⭐ Избранное</span>')
    if abs(card.feedback_adjustment) >= 0.05:
        badges.append(f'<span class="lh-badge ok">📈 Обратная связь {card.feedback_adjustment:+.1f}</span>')
    return "".join(badges)


def render_contact_cell(card: LeadCard) -> str:
    access = evaluate_contact(card.source, card.contact)
    methods = card.contact.methods[:5]
    if not methods:
        status = CONTACT_STATUS_LABELS.get(card.contact_status, card.contact_status)
        status_icon = CONTACT_STATUS_ICONS.get(card.contact_status, "❔")
        note = (
            "Площадка ограничивает контакт (отклик/ставка/рейтинг) — лид не в основном поиске."
            if access.platform_limited
            else "Прямой контакт с автором не найден — лид относится к разделу «Нет прямого контакта»."
        )
        return (
            f'<div class="lh-cell-value"><div class="lh-contact-status">{status_icon} {esc(status)}</div>'
            f'{esc(note)}<div class="lh-evidence">{access.source_category_label}: {esc(access.note)}</div></div>'
        )
    links = []
    for method in methods:
        links.append(
            f'<a class="lh-contact-link" href="{safe_href(method.url)}" target="_blank" rel="noopener noreferrer">↗ {esc(method.label)}</a>'
        )
    status = CONTACT_STATUS_LABELS.get(card.contact_status, card.contact_status)
    status_icon = CONTACT_STATUS_ICONS.get(card.contact_status, "❔")
    if access.platform_limited:
        policy = f'<div class="lh-evidence">🔴 {esc(access.source_category_label)} · {esc(access.note)}</div>'
    elif access.direct_contact:
        registration = (
            f" · {esc(access.registration_note)}" if access.registration_required and access.registration_note else " · регистрация и рейтинг не требуются"
        )
        policy = (
            f'<div class="lh-evidence">🟢 {esc(access.source_category_label)} · Можно написать напрямую: {esc(access.method)}{registration}</div>'
        )
    else:
        policy = (
            f'<div class="lh-evidence">🔴 Прямой контакт не подтверждён ({esc(access.method)}). '
            f'{esc(access.note)}</div>'
        )
    return f'<div class="lh-contact-status">{status_icon} {esc(status)}</div>' + "".join(links) + policy


def render_card_header(card: LeadCard) -> None:
    author = card.author_name or card.author_username or "не раскрыт"
    community = f" · {card.community}" if card.community and card.community not in (card.source_label, author) else ""
    published = format_dt(card.published_at, fallback="дата не указана")
    discovered = format_dt(card.discovered_at)
    summary = card.task_summary or truncate(card.body.replace("\n", " "), 300) or card.title
    score_label = f"{card.score:.0f}" if card.is_commercial else "—"
    score_sub = "балл" if card.is_commercial else "не заказ"
    st.html(
        f"""
        <div class="lh-head">
          <div class="lh-score {score_css(card)}">{score_label}<small>{score_sub}</small></div>
          <div class="lh-headline">
            <div class="lh-badges">{build_badges(card)}</div>
            <div class="lh-title">{esc(card.title or card.task_summary or 'Без заголовка')}</div>
            <div class="lh-meta">
              <span>👤 {esc(author)}{esc(community)}</span>
              <span>🗓 Опубликовано: {esc(published)}</span>
              <span>📥 Найдено: {esc(discovered)}</span>
              <span>🌐 {esc(language_label(card.language))}</span>
              <span>📍 {esc(country_label(card.country))}</span>
            </div>
          </div>
        </div>
        <div class="lh-summary">{esc(summary)}</div>
        """
    )
    if card.budget_stated and (card.budget_min is not None or card.budget_max is not None):
        budget_html = f"<strong>{esc(format_budget(card.budget_min, card.budget_max, card.budget_currency))}</strong>"
        if card.budget_evidence:
            budget_html += f'<div class="lh-evidence">Из текста: «{esc(truncate(card.budget_evidence, 120))}»</div>'
    else:
        budget_html = "не указан"
    if card.estimated_revenue_min is not None and card.estimated_revenue_max is not None and card.is_commercial:
        revenue_html = (
            f"{esc(format_budget(card.estimated_revenue_min, card.estimated_revenue_max, card.estimated_revenue_currency, approx=True))}"
            '<div class="lh-evidence">Оценка AI, не факт из публикации</div>'
        )
    else:
        revenue_html = "—"
    source_detail = esc(card.source_label)
    if card.community:
        source_detail += f'<div class="lh-evidence">{esc(truncate(card.community, 80))}</div>'
    st.html(
        f"""
        <div class="lh-grid">
          <div class="lh-cell">
            <div class="lh-cell-label">Источник и даты</div>
            <div class="lh-cell-value">
              <strong>{source_detail}</strong><br>
              Тип: {esc(LEAD_TYPE_LABELS.get(card.lead_type, card.lead_type))}<br>
              Опубликовано: {esc(published)}<br>
              Обнаружено: {esc(discovered)}<br>
              Язык: {esc(language_label(card.language))} · Страна: {esc(country_label(card.country))}
            </div>
          </div>
          <div class="lh-cell">
            <div class="lh-cell-label">Бюджет и оценка</div>
            <div class="lh-cell-value">
              Бюджет заказчика: {budget_html}<br>
              Потенциальный доход: {revenue_html}<br>
              Услуга: <strong>{esc(card.recommended_service or card.service_label or '—')}</strong><br>
              Вероятность заказа: <strong>{card.intent_score * 100:.0f}%</strong> · Выполнимость: <strong>{card.feasibility_score * 100:.0f}%</strong>
            </div>
          </div>
          <div class="lh-cell">
            <div class="lh-cell-label">Способ связи</div>
            {render_contact_cell(card)}
          </div>
        </div>
        """
    )
    facts = card.facts[:6] or ["Факты не выделены."]
    assumptions = card.assumptions[:6]
    facts_html = "".join(f"<li>{esc(item)}</li>" for item in facts)
    assumptions_html = "".join(f"<li>{esc(item)}</li>" for item in assumptions) if assumptions else "<li>Предположений нет.</li>"
    flags_html = ""
    if card.red_flags:
        flags_html = '<div class="lh-flags"><strong>⚠️ Красные флаги:</strong> ' + "; ".join(esc(f) for f in card.red_flags[:4]) + "</div>"
    st.html(
        f"""
        <div class="lh-two">
          <div class="lh-facts"><div class="lh-box-title">✓ Факты из публикации</div><ul>{facts_html}</ul></div>
          <div class="lh-assume"><div class="lh-box-title">≈ Предположения AI</div><ul>{assumptions_html}</ul></div>
        </div>
        {flags_html}
        """
    )


def render_reply_block(card: LeadCard, settings: Settings, repo: Database, view: str) -> None:
    if not card.is_commercial:
        return
    st.html('<div class="lh-section-label">✍️ AI-ответ <span class="lh-muted">— черновик, отправка только вручную</span></div>')
    variants = {v.style: v for v in card.variants if v.body}
    if card.reply is not None:
        styles = [s.value for s in ReplyStyle]
        active_style = card.reply.style if card.reply.style in styles else ReplyStyle.DETAILED.value
        if active_style not in variants and card.reply.body:
            variants[active_style] = None  # type: ignore[assignment]
        labels = {s: REPLY_STYLE_LABELS.get(s, s) for s in styles}
        default_idx = styles.index(active_style)
        selected_label = st.selectbox(
            "Вариант ответа", [labels[s] for s in styles], index=default_idx,
            key=f"lh_style_{view}_{card.id}",
        )
        selected_style = next(s for s in styles if labels[s] == selected_label)
        variant = variants.get(selected_style)
        if selected_style == active_style:
            saved_body = card.reply.body
            saved_generator = card.reply.generator
            saved_edited = card.reply.is_user_edited
            saved_lang = card.reply.language
            saved_updated = card.reply.updated_at
        elif variant is not None:
            saved_body = variant.body
            saved_generator = variant.generator
            saved_edited = False
            saved_lang = variant.language
            saved_updated = variant.updated_at
        else:
            saved_body = ""
            saved_generator = "—"
            saved_edited = False
            saved_lang = "ru" if (card.language or "").startswith("ru") else "en"
            saved_updated = None
        if saved_body:
            text = st.text_area(
                "Черновик ответа", value=saved_body, height=180, key=f"lh_reply_{view}_{card.id}_{selected_style}",
                label_visibility="collapsed",
            )
            gen = "Qwen" if saved_generator.startswith("qwen") else ("вручную" if saved_generator == "manual-edit" else "локальный шаблон")
            edited = " · отредактировано вручную" if saved_edited else ""
            st.caption(f"Стиль: {REPLY_STYLE_LABELS.get(selected_style, selected_style)} · язык: {language_label(saved_lang)} · генератор: {gen}{edited} · обновлён {format_dt(saved_updated)}")
            b1, b2, b3 = st.columns(3)
            with b1:
                if st.button("💾 Сохранить ответ", key=f"lh_save_reply_{view}_{card.id}_{selected_style}", width="stretch"):
                    new_body = (text or "").strip()
                    if not new_body:
                        set_flash("warning", "Пустой ответ нельзя сохранить.")
                    elif new_body == saved_body.strip():
                        set_flash("info", "Изменений нет — ответ уже сохранён.")
                    else:
                        repo.save_reply(card.id, saved_lang, new_body, "manual-edit", style=selected_style, is_user_edited=True)
                        log_event(repo, "reply", f"Ответ на лид #{card.id} отредактирован вручную ({REPLY_STYLE_LABELS.get(selected_style, selected_style)}).", lead_id=card.id)
                        set_flash("success", "Ответ сохранён. Теперь его можно скопировать и отправить вручную на исходной платформе.")
                    st.rerun()
            with b2:
                if st.button("🎲 Перегенерировать стиль", key=f"lh_regen_{view}_{card.id}_{selected_style}", width="stretch"):
                    with st.spinner("Генерирую новый вариант ответа…"):
                        new_reply = regenerate_reply(repo, settings, card.id, use_llm=settings.llm_enabled, style=selected_style, make_active=True)
                    if new_reply:
                        gen_name = "Qwen" if new_reply.generator.startswith("qwen") else "локальный шаблон"
                        log_event(repo, "reply", f"Ответ на лид #{card.id} перегенерирован ({REPLY_STYLE_LABELS.get(selected_style, selected_style)}, {gen_name}).", lead_id=card.id)
                        set_flash("success", f"Вариант «{REPLY_STYLE_LABELS.get(selected_style, selected_style)}» перегенерирован ({gen_name}) и стал активным черновиком.")
                    else:
                        set_flash("warning", "Не удалось перегенерировать ответ.")
                    st.rerun()
            with b3:
                copy_button(saved_body, f"reply_{view}_{card.id}_{selected_style}", "📋 Скопировать ответ")
            st.caption("Несохранённые правки не переносятся при переключении стиля. Перед копированием нажмите «Сохранить ответ».")
        else:
            st.caption("Для этого стиля ответ ещё не подготовлен.")
            if st.button("✨ Подготовить все варианты ответа", key=f"lh_make_reply_{view}_{card.id}", width="stretch"):
                with st.spinner("Генерирую 4 варианта ответа…"):
                    prepare_reply_variants(repo, settings, card.id, use_llm=settings.llm_enabled, overwrite=False)
                log_event(repo, "reply", f"Подготовлены варианты ответа для лида #{card.id}.", lead_id=card.id)
                set_flash("success", "Варианты ответа подготовлены. Проверьте их перед отправкой.")
                st.rerun()
    else:
        st.caption("Черновик для этого заказа ещё не подготовлен.")
        if st.button("✨ Подготовить ответ", key=f"lh_make_reply_{view}_{card.id}", width="stretch"):
            with st.spinner("Генерирую 4 варианта ответа…"):
                prepare_reply_variants(repo, settings, card.id, use_llm=settings.llm_enabled, overwrite=False)
            log_event(repo, "reply", f"Подготовлены варианты ответа для лида #{card.id}.", lead_id=card.id)
            set_flash("success", "Варианты ответа подготовлены. Проверьте их перед отправкой.")
            st.rerun()


def render_feedback_block(card: LeadCard, repo: Database, learner: FeedbackLearner, view: str) -> None:
    existing = ""
    if card.feedback:
        chips = "".join(
            f'<span class="lh-badge soft">{esc(FEEDBACK_LABELS.get(fb.kind.value, fb.kind.value))}'
            f'{(" · " + esc(truncate(fb.note, 60))) if fb.note else ""}</span>'
            for fb in card.feedback[-4:]
        )
        existing = f'<div class="lh-badges" style="margin-bottom:8px">{chips}</div>'
    title = f"📊 Обратная связь и обучение{(' · отзывов: ' + str(len(card.feedback))) if card.feedback else ''}"
    with st.expander(title, expanded=False):
        if existing:
            st.html(existing)
        c1, c2, c3 = st.columns([1.5, 1.3, 0.9])
        with c1:
            labels = [FEEDBACK_LABELS[k] for k in FEEDBACK_KEYS]
            selected = st.selectbox("Ваша оценка", labels, key=f"lh_fb_kind_{view}_{card.id}")
        with c2:
            note = st.text_input("Комментарий (необязательно)", key=f"lh_fb_note_{view}_{card.id}", placeholder="Например: реальный заказ, клиент ответил")
        with c3:
            st.write("")
            if st.button("Записать отзыв", key=f"lh_fb_save_{view}_{card.id}", width="stretch"):
                kind = FEEDBACK_KEYS[labels.index(selected)]
                result = learner.apply_feedback(card, kind, note)
                log_event(repo, "feedback", f"Отзыв по лиду #{card.id}: {FEEDBACK_LABELS.get(kind, kind)}. Оценка {result.previous_score:.1f} → {result.new_score:.1f}.", lead_id=card.id)
                set_flash(
                    "success",
                    f"{result.note} Оценка этого заказа: {result.previous_score:.1f} → {result.new_score:.1f}, "
                    f"локальная корректировка {result.adjustment_now:+.1f}.",
                )
                st.rerun()
        st.caption("Отзыв обновляет локальные веса признаков (источник, услуга, бюджет, слова) и пересчитывает оценки. Данные не отправляются внешним моделям.")


def render_lead_card(card: LeadCard, settings: Settings, repo: Database, learner: FeedbackLearner, view: str) -> None:
    with st.container(border=True):
        render_card_header(card)

        # Row 1: external links and copy actions
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.link_button("🔗 Открыть оригинал", card.url, width="stretch")
        with c2:
            if is_http_url(card.contact.profile_url):
                st.link_button("👤 Открыть профиль", card.contact.profile_url or "#", width="stretch")
            else:
                st.button("👤 Профиль не указан", key=f"lh_no_profile_{view}_{card.id}", disabled=True, width="stretch", help="В исходных данных нет публичной ссылки на профиль автора.")
        with c3:
            copy_button(card.url, f"link_{view}_{card.id}", "🔗 Скопировать ссылку")
        with c4:
            contact_value = card.contact.copy_value()
            if contact_value:
                copy_button(contact_value, f"contact_{view}_{card.id}", "📋 Скопировать контакт")
            else:
                copy_disabled("📋 Контакт не найден", f"lh_no_contact_{view}_{card.id}")

        # Row 2: state actions
        a1, a2, a3, a4 = st.columns(4)
        with a1:
            fav_label = "⭐ Убрать из избранного" if card.is_favorite else "☆ В избранное"
            if st.button(fav_label, key=f"lh_fav_{view}_{card.id}", width="stretch"):
                new_val = repo.toggle_favorite(card.id)
                log_event(repo, "lead", f"Лид #{card.id}: {'добавлен в избранное' if new_val else 'убран из избранного'}.", lead_id=card.id)
                set_flash("success", "Добавлено в избранное." if new_val else "Удалено из избранного.")
                st.rerun()
        with a2:
            if card.status == "hidden":
                if st.button("↩️ Вернуть из скрытых", key=f"lh_unhide_{view}_{card.id}", width="stretch"):
                    repo.set_status(card.id, LeadStatus.NEW)
                    log_event(repo, "lead", f"Лид #{card.id} возвращён из скрытых.", lead_id=card.id)
                    set_flash("info", "Лид возвращён в новые.")
                    st.rerun()
            else:
                if st.button("🙈 Скрыть лид", key=f"lh_hide_{view}_{card.id}", width="stretch"):
                    repo.set_status(card.id, LeadStatus.HIDDEN)
                    log_event(repo, "lead", f"Лид #{card.id} скрыт.", lead_id=card.id)
                    set_flash("info", "Лид скрыт. Вернуть его или посмотреть скрытые можно в разделе «Фильтры» → статус «Скрыт».")
                    st.rerun()
        with a3:
            if card.status == "new":
                if st.button("✅ Отметить обработанным", key=f"lh_proc_{view}_{card.id}", width="stretch"):
                    repo.set_status(card.id, LeadStatus.PROCESSED)
                    log_event(repo, "lead", f"Лид #{card.id} отмечен обработанным.", lead_id=card.id)
                    set_flash("success", "Лид отмечен как обработанный. Он остался в базе и доступен в других разделах.")
                    st.rerun()
            elif card.status == "archived":
                if st.button("↩️ Вернуть из архива", key=f"lh_unarch_{view}_{card.id}", width="stretch"):
                    repo.set_status(card.id, LeadStatus.NEW)
                    log_event(repo, "lead", f"Лид #{card.id} возвращён из архива.", lead_id=card.id)
                    set_flash("info", "Лид возвращён из архива в новые.")
                    st.rerun()
            elif card.status == "processed":
                if st.button("↩️ Вернуть в новые", key=f"lh_proc_{view}_{card.id}", width="stretch"):
                    repo.set_status(card.id, LeadStatus.NEW)
                    log_event(repo, "lead", f"Лид #{card.id} возвращён в новые.", lead_id=card.id)
                    set_flash("info", "Лид возвращён в новые.")
                    st.rerun()
            else:
                st.caption("Лид скрыт — верните его кнопкой слева.")
        with a4:
            if card.status != "archived":
                if st.button("🗄 В архив", key=f"lh_arch_{view}_{card.id}", width="stretch"):
                    repo.set_status(card.id, LeadStatus.ARCHIVED)
                    log_event(repo, "lead", f"Лид #{card.id} перемещён в архив.", lead_id=card.id)
                    set_flash("info", "Лид перемещён в архив.")
                    st.rerun()
            else:
                st.caption("Лид в архиве")

        render_reply_block(card, settings, repo, view)
        render_feedback_block(card, repo, learner, view)
        with st.expander("🧠 Почему такой балл", expanded=False):
            explanations = card.score_breakdown.get("explanations", []) if isinstance(card.score_breakdown, dict) else []
            if explanations:
                items = "".join(f"<li>{esc(e)}</li>" for e in explanations)
                st.html(f'<ul style="margin:0;padding-left:18px;font-size:.83rem;line-height:1.55;color:#d5e1f2">{items}</ul>')
            if card.reasoning:
                st.caption(card.reasoning)
            st.caption(
                f"Анализатор: {card.analyzer} · уверенность: {card.confidence:.2f} · база: {card.base_score:.1f} · "
                f"обратная связь: {card.feedback_adjustment:+.1f} → итог: {card.score:.1f}. "
                "Порог: 90+ очень перспективный, 75–89 перспективный, 50–74 требует проверки, <50 низкий приоритет."
            )
        with st.expander("📄 Текст публикации", expanded=False):
            full = card.full_text
            st.text(full[:5000] + ("…" if len(full) > 5000 else ""))


# ---------------------------------------------------------------------------
# Lead lists, search, filters
# ---------------------------------------------------------------------------

def paginate(cards: list[LeadCard], page_key: str) -> tuple[list[LeadCard], int, int]:
    total_pages = max(1, (len(cards) + PAGE_SIZE - 1) // PAGE_SIZE)
    page = min(max(1, int(st.session_state.get(page_key, 1))), total_pages)
    start = (page - 1) * PAGE_SIZE
    return cards[start : start + PAGE_SIZE], page, total_pages


def pagination_controls(page_key: str, page: int, total_pages: int, key_prefix: str) -> None:
    if total_pages <= 1:
        return
    p1, p2, p3 = st.columns([1, 2, 1])
    with p1:
        if st.button("← Назад", disabled=page <= 1, key=f"{key_prefix}_prev", width="stretch"):
            st.session_state[page_key] = page - 1
            st.rerun()
    with p2:
        st.html(f'<div style="text-align:center;color:#8ea3c2;font-size:.84rem;padding-top:8px">Страница {page} из {total_pages}</div>')
    with p3:
        if st.button("Вперёд →", disabled=page >= total_pages, key=f"{key_prefix}_next", width="stretch"):
            st.session_state[page_key] = page + 1
            st.rerun()


def render_cards(cards: list[LeadCard], settings: Settings, repo: Database, learner: FeedbackLearner, view: str, page_key: str, key_prefix: str) -> None:
    page_cards, page, total_pages = paginate(cards, page_key)
    st.caption(f"Найдено: {len(cards)} · страница {page} из {total_pages} · на странице {len(page_cards)}")
    for card in page_cards:
        if card.source == "telegram":
            render_telegram_card(card, settings, repo, learner, view)
        else:
            render_lead_card(card, settings, repo, learner, view)
    pagination_controls(page_key, page, total_pages, key_prefix)


def list_toolbar(repo: Database, view: str, *, show_commercial_toggle: bool = False) -> tuple[str, str, bool]:
    f1, f2, f3 = st.columns([2.4, 1.2, 1])
    with f1:
        query = st.text_input("Поиск", placeholder="Слова или фразы в кавычках…", key=f"lh_list_q_{view}", label_visibility="collapsed")
    with f2:
        sort = st.selectbox("Сортировка", list(SORT_LABELS.values()), key=f"lh_list_sort_{view}", label_visibility="collapsed")
    with f3:
        if st.button("🔄 Обновить", key=f"lh_list_refresh_{view}", width="stretch"):
            st.rerun()
    sort_key = next(k for k, v in SORT_LABELS.items() if v == sort)
    only_commercial = False
    if show_commercial_toggle:
        only_commercial = st.toggle("Только коммерческие заказы", value=False, key=f"lh_list_only_commercial_{view}")
    return query, sort_key, only_commercial


def render_standard_list(view: str, settings: Settings, repo: Database, learner: FeedbackLearner, *, best: bool = False) -> None:
    subtitles = {
        "best_direct": "Лучшие прямые заказы: оценка от 75 баллов, коммерческий заказ, свежие 7 дней, только RU/EN, RUB/USD или без бюджета и только с прямым контактом автора. Рейтинг площадок и отзывы не требуются.",
        "today": "Новые заказы за последние 24 часа: только RU/EN, RUB/USD или без бюджета, только с прямым контактом автора и без бирж/рейтингов.",
        "budget": "Заказы с явно указанным бюджетом в рублях или долларах (без пересчёта валют). Только RU/EN, свежие 7 дней и с прямым контактом автора.",
        "ru": "Русскоязычные заказы за последние 7 дней: только с прямым контактом автора, RUB/USD или без бюджета, без бирж.",
        "en": "Англоязычные заказы за последние 7 дней: только с прямым контактом автора, RUB/USD или без бюджета, без бирж.",
        "budget_rub": "Заказы с бюджетом в рублях за последние 7 дней: только RU/EN, прямой контакт автора, без пересчёта из других валют.",
        "budget_usd": "Заказы с бюджетом в долларах за последние 7 дней: только RU/EN, прямой контакт автора, без пересчёта в рубли.",
        "no_budget": "Заказы без указанного бюджета за последние 7 дней: только RU/EN, только с прямым контактом автора, без бирж. Это полноценные заказы с открытым контактом — сумму уточняйте в переписке.",
        "no_contact": "Публикации без подтверждённого прямого контакта с автором: они не попадают в основные списки и показаны здесь отдельно. Связь возможна только если вы сами найдёте открытый способ связаться с автором.",
        "old": "Публикации старше 7 дней. Хранятся отдельно от свежих заказов; период и остальные условия можно уточнить в «Фильтрах».",
        "all": "Все реально найденные публикации по правилам v5: только RU/EN, RUB/USD или без бюджета, только основные источники и прямой контакт, свежие 7 дней. Скрытые лиды не показываются — их можно вернуть в «Фильтрах».",
        "best": "Лучшие заказы: оценка от 75 баллов, коммерческий заказ с высокой выполнимостью. Оценки не завышаются: 90+ — очень перспективный, 75–89 — перспективный.",
        "telegram": "Заказы из публичных Telegram-каналов и групп. Если раздел пуст, проверьте доступ к t.me или настройте Telethon в «Настройках источников».",
        "other": "Коммерческие заказы из основных источников, кроме Telegram: GitHub, Reddit, Hacker News, RSS. Только RU/EN, RUB/USD или без бюджета и только с прямым контактом автора.",
        "favorites": "Лиды, которые вы добавили в избранное. Здесь можно снять отметку, скрыть лид или подготовить ответ.",
        "replies": "Заказы с подготовленными AI-ответами. Для каждого доступны 4 стиля: короткий, подробный, деловой и дружелюбный; текст можно редактировать и копировать вручную.",
    }
    section_head(view, subtitles.get(view, ""))
    query, sort_key, only_commercial = list_toolbar(repo, view, show_commercial_toggle=(view in {"all", "other"}))
    direct_views = {
        "best_direct", "today", "budget", "ru", "en", "budget_rub", "budget_usd",
        "no_budget", "no_contact", "old",
    }
    if view in direct_views:
        cards = repo.query_view(view, min_show=settings.min_score_to_show, best_min=BEST_MIN_SCORE, search=query, sort=sort_key)
    elif view == "best":
        cards = repo.query_view("best", min_show=settings.min_score_to_show, best_min=BEST_MIN_SCORE, search=query, sort=sort_key)
    elif view == "all":
        cards = repo.search_leads(LeadFilters(query=query, sort=sort_key, include_noncommercial=not only_commercial))
    elif view == "replies":
        cards = repo.query_view("replies", min_show=0, best_min=0, search=query, sort=sort_key)
    else:
        cards = repo.query_view(view, min_show=settings.min_score_to_show, best_min=BEST_MIN_SCORE, search=query, sort=sort_key)
        if only_commercial:
            cards = [c for c in cards if c.is_commercial]

    if not cards:
        messages = {
            "all": ("🗂", "Публикаций пока нет", "Нажмите «🚀 Начать поиск» в боковой панели. В основной список попадают только свежие RU/EN-заказы с прямым контактом; остальные — в «Нет прямого контакта» и «Старые публикации»."),
            "best": ("⭐", f"Пока нет заказов с оценкой ≥ {BEST_MIN_SCORE:.0f}", "Запустите поиск или загляните в «Все найденные лиды» / «Фильтры»: там могут быть заказы с оценкой 50–74, требующие проверки."),
            "best_direct": ("🎯", f"Пока нет прямых заказов с оценкой ≥ {BEST_MIN_SCORE:.0f}", "Нужны свежие заказы (7 дней) с прямым контактом автора. Запустите поиск или проверьте «Диагностику источников»."),
            "today": ("🆕", "Заказов за 24 часа пока нет", "Запустите поиск или смотрите «Лучшие прямые заказы» / «За 7 дней»."),
            "budget": ("💰", "Заказов с бюджетом пока нет", "Нужны публикации с явно указанной суммой в ₽ или $. Другие валюты не учитываются и не пересчитываются."),
            "ru": ("📘", "Русскоязычных заказов пока нет", "Запустите поиск: учитываются только русскоязычные публикации с прямым контактом."),
            "en": ("📗", "Англоязычных заказов пока нет", "Запустите поиск: учитываются только англоязычные публикации с прямым контактом."),
            "budget_rub": ("₽", "Заказов с бюджетом в рублях пока нет", "Публикации с суммой в EUR/GBP/UAH и других валютах не показываются и не пересчитываются."),
            "budget_usd": ("$", "Заказов с бюджетом в долларах пока нет", "Публикации с другой валютой не пересчитываются в доллары."),
            "no_budget": ("💸", "Заказов без бюджета пока нет", "Здесь публикации без указанной суммы, но с прямым контактом автора."),
            "no_contact": ("🚫", "Публикаций без прямого контакта пока нет", "Если у публикации нет @username, email, формы или открытого профиля — она попадёт сюда и не будет показываться в основных списках."),
            "old": ("📦", "Старых публикаций пока нет", "Здесь публикации старше 7 дней. Запустите поиск или посмотрите свежие разделы."),
            "telegram": ("✈️", "Telegram-заказов пока нет", "Публичное веб-превью <code>t.me/s/</code> доступно только для публичных каналов и зависит от сети. Для каналов и публичных групп настройте Telethon: <code>python -m bidloom.cli login-telegram</code>."),
            "other": ("🌐", "Заказов из других источников пока нет", "Проверьте «Настройки источников»: GitHub, Reddit, Hacker News и RSS должны быть включены. Биржи исключены из основного поиска."),
            "favorites": ("❤️", "В избранном пусто", "Нажмите «☆ В избранное» в карточке интересного лида — он появится здесь."),
            "replies": ("🤖", "AI-ответов пока нет", "Черновики создаются автоматически для подходящих заказов с оценкой ≥ 45. Также можно нажать «✨ Подготовить ответ» в карточке заказа."),
        }
        icon, title, text = messages.get(view, ("📭", "Пусто", "Нет данных."))
        if query.strip():
            empty_state("🔎", "Ничего не найдено", "Измените поисковый запрос или сбросьте его.")
        else:
            empty_state(icon, title, text)
        return
    render_cards(cards, settings, repo, learner, view, f"lh_page_{view}", f"list_{view}")


def render_search_page(settings: Settings, repo: Database, learner: FeedbackLearner) -> None:
    section_head("search", "Поиск по словам и фразам по свежим (7 дней) RU/EN-заказам с прямым контактом автора из основных источников (бюджет в ₽/$ или без суммы). Расширить выборку можно в «Фильтрах».")
    with st.form("lh_search_form", border=False):
        c1, c2, c3, c4 = st.columns([3, 1.4, 1, 1])
        with c1:
            query = st.text_input("Поисковый запрос", value=st.session_state.get("lh_search_query", ""), placeholder='Например: "нужен парсер" Python', label_visibility="collapsed")
        with c2:
            sort_label = st.selectbox("Сортировка", list(SORT_LABELS.values()), index=list(SORT_LABELS.keys()).index(st.session_state.get("lh_search_sort", "score")), key="lh_search_sort_widget", label_visibility="collapsed")
        with c3:
            only_commercial = st.checkbox("Только заказы", value=bool(st.session_state.get("lh_search_only_commercial", True)), key="lh_search_only_commercial_widget")
        with c4:
            submitted = st.form_submit_button("🔎 Найти", type="primary", width="stretch")
    if submitted or query != st.session_state.get("lh_search_query", ""):
        st.session_state["lh_search_query"] = query
        st.session_state["lh_search_sort"] = next(k for k, v in SORT_LABELS.items() if v == sort_label)
        st.session_state["lh_search_only_commercial"] = only_commercial
        st.session_state["lh_page_search"] = 1
        if query.strip():
            log_event(repo, "search", f"Поиск по базе: «{truncate(query, 120)}».", meta={"query": query[:200]})

    saved_query = st.session_state.get("lh_search_query", "")
    if not saved_query.strip():
        empty_state("🔎", "Введите запрос", "Например: <code>Telegram-бота</code>, <code>парсер Python</code> или <code>\"нужен разработчик\"</code>. Поиск идёт по заголовкам, тексту, авторам, сообществам и сути задачи.")
        return
    filters = LeadFilters(
        query=saved_query,
        sort=st.session_state.get("lh_search_sort", "score"),
        include_noncommercial=not bool(st.session_state.get("lh_search_only_commercial", True)),
    )
    cards = repo.search_leads(filters)
    if not cards:
        empty_state("🔎", "Ничего не найдено", "Попробуйте другие слова или снимите переключатель «Только заказы».")
        return
    st.caption(f"По запросу «{saved_query}» найдено: {len(cards)}")
    if st.button("⬇️ Экспортировать найденное (CSV)", key="lh_export_search"):
        set_flash("success", "CSV с результатами поиска подготовлен к скачиванию.")
    with st.expander("⬇️ Скачать результаты поиска", expanded=False):
        st.download_button(
            "Скачать CSV", data=build_csv_from_cards(cards), file_name=f"bidloom_search_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv", key="lh_download_search",
        )
    render_cards(cards, settings, repo, learner, "search", "lh_page_search", "search")


# ---- Filters page ---------------------------------------------------------

def _filter_defaults() -> dict[str, Any]:
    return {
        "flt_query": "", "flt_sources": [], "flt_languages": [], "flt_countries": [], "flt_services": [],
        "flt_types": [], "flt_statuses": [], "flt_urgencies": [], "flt_budget": "Любой",
        "flt_budget_min": None, "flt_budget_max": None, "flt_score": (0, 100), "flt_probability": 0,
        "flt_fit": 0, "flt_contact": CONTACT_FILTER_LABELS["any"], "flt_only_commercial": False, "flt_include_hidden": False,
        "flt_date_field": "Дата обнаружения", "flt_period": "За 7 дней", "flt_date_from": None, "flt_date_to": None,
        "flt_sort": SORT_LABELS["score"],
    }


def reset_filters() -> None:
    for key in list(st.session_state.keys()):
        if str(key).startswith("flt_"):
            del st.session_state[key]
    set_flash("info", "Фильтры сброшены.")


def ensure_filter_defaults() -> None:
    for key, value in _filter_defaults().items():
        if key not in st.session_state:
            st.session_state[key] = value


def apply_filter_preset(preset: str) -> None:
    ensure_filter_defaults()
    if preset == "hot":
        st.session_state["flt_score"] = (75, 100)
        st.session_state["flt_only_commercial"] = True
        st.session_state["flt_types"] = []
    elif preset == "budget":
        st.session_state["flt_budget"] = BUDGET_FILTER_LABELS["stated"]
        st.session_state["flt_only_commercial"] = True
    elif preset == "direct":
        st.session_state["flt_contact"] = CONTACT_FILTER_LABELS["direct"]
    elif preset == "urgent":
        st.session_state["flt_urgencies"] = ["Срочно"]
        st.session_state["flt_only_commercial"] = True
    elif preset == "fresh":
        st.session_state["flt_period"] = "За 24 часа"
        st.session_state["flt_sort"] = SORT_LABELS["published"]
    elif preset == "telegram":
        st.session_state["flt_sources"] = ["Telegram"]
    st.session_state["flt_page"] = 1


def build_filters_from_state(repo: Database, settings: Settings) -> LeadFilters:
    ensure_filter_defaults()
    ss = st.session_state
    source_map = {a.label: k for k, a in build_all_adapters(settings).items() if is_main_source(k)}
    service_map = {v: k for k, v in SERVICE_LABELS.items()}
    type_map = {v: k for k, v in LEAD_TYPE_LABELS.items()}
    country_map = {country_label(c["value"]): c["value"] for c in repo.filter_options()["countries"]}
    status_map = {v: k for k, v in LEAD_STATUS_LABELS.items()}
    urgency_map = {v: k for k, v in URGENCY_LABELS.items()}
    contact_map = {v: k for k, v in CONTACT_FILTER_LABELS.items()}
    budget_map = {v: k for k, v in BUDGET_FILTER_LABELS.items()}
    sort_map = {v: k for k, v in SORT_LABELS.items()}
    language_map = {v: k for k, v in LANGUAGE_FILTER_OPTIONS.items()}
    period_map = {v: k for k, v in DATE_PERIODS.items()}

    budget = budget_map.get(ss["flt_budget"], "any")
    score_lo, score_hi = ss["flt_score"]
    period_key = period_map.get(ss["flt_period"], "7")
    days = int(period_key) if period_key.isdigit() else None
    fresh_days = days
    date_from = date_to = None
    if period_key == "custom":
        if ss.get("flt_date_from"):
            date_from = datetime.combine(ss["flt_date_from"], dt_time.min, tzinfo=UTC)
        if ss.get("flt_date_to"):
            date_to = datetime.combine(ss["flt_date_to"], dt_time.max, tzinfo=UTC)
    contact_key = contact_map.get(ss.get("flt_contact", CONTACT_FILTER_LABELS["any"]), "any")
    contact_group = "none" if contact_key == "none" else "direct"
    return LeadFilters(
        query=ss.get("flt_query", ""),
        sources=[source_map[s] for s in ss.get("flt_sources", []) if s in source_map],
        languages=[language_map[s] for s in ss.get("flt_languages", []) if s in language_map],
        countries=[country_map[s] for s in ss.get("flt_countries", []) if s in country_map],
        services=[service_map[s] for s in ss.get("flt_services", []) if s in service_map],
        lead_types=[type_map[t] for t in ss.get("flt_types", []) if t in type_map],
        statuses=[status_map[s] for s in ss.get("flt_statuses", []) if s in status_map],
        urgencies=[urgency_map[u] for u in ss.get("flt_urgencies", []) if u in urgency_map],
        budget=budget,
        budget_min_rub=ss.get("flt_budget_min") or None,
        budget_max_rub=ss.get("flt_budget_max") or None,
        min_score=float(score_lo) if score_lo and score_lo > 0 else None,
        max_score=float(score_hi) if score_hi is not None and score_hi < 100 else None,
        min_commercial_probability=float(ss.get("flt_probability", 0)) / 100.0,
        min_fit=(float(ss.get("flt_fit", 0)) / 100.0) if ss.get("flt_fit", 0) > 0 else None,
        contact=contact_key,
        contact_group=contact_group,
        only_ru_en=True,
        include_unsupported_currency=False,
        include_limited_sources=False,
        include_noncommercial=not bool(ss.get("flt_only_commercial", False)),
        include_hidden=bool(ss.get("flt_include_hidden", False)),
        date_field="discovered" if ss.get("flt_date_field") == "Дата обнаружения" else "published",
        days=days, fresh_days=fresh_days, date_from=date_from, date_to=date_to,
        sort=sort_map.get(ss.get("flt_sort"), "score"),
    )


def render_filters_page(settings: Settings, repo: Database, learner: FeedbackLearner) -> None:
    section_head("filters", "Все фильтры работают совместно (логика И). Настройте нужные условия, затем нажмите «Применить фильтры». Скрытые лиды включаются отдельным переключателем.")
    ensure_filter_defaults()

    panel_title("Быстрые наборы")
    p1, p2, p3, p4, p5, p6 = st.columns(6)
    presets = [
        (p1, "🔥 Горячие ≥75", "hot"), (p2, "💰 Есть бюджет", "budget"), (p3, "💬 С контактом", "direct"),
        (p4, "⚡ Срочные", "urgent"), (p5, "🕒 Свежие за 24ч", "fresh"), (p6, "✈️ Telegram", "telegram"),
    ]
    for col, label, key in presets:
        with col:
            if st.button(label, key=f"lh_preset_{key}", width="stretch"):
                apply_filter_preset(key)
                st.rerun()
    if st.button("♻️ Сбросить фильтры", key="lh_filter_reset_top"):
        reset_filters()
        st.rerun()

    options = repo.filter_options()
    country_labels = sorted({country_label(c["value"]) for c in options["countries"]} | set())
    service_labels = sorted({v for v in SERVICE_LABELS.values() if v != SERVICE_LABELS["none"]})
    type_labels = [LEAD_TYPE_LABELS[k] for k in LEAD_TYPE_LABELS]
    status_labels = list(LEAD_STATUS_LABELS.values())
    source_labels = [a.label for k, a in build_all_adapters(settings).items() if is_main_source(k)]
    language_labels = list(LANGUAGE_FILTER_OPTIONS.keys())

    with st.expander("🔎 Текст, источник, язык, страна", expanded=True):
        st.text_input("Слова или фразы (в кавычках — точная фраза)", key="flt_query", placeholder='Например: "нужен парсер" Python')
        c1, c2 = st.columns(2)
        with c1:
            st.multiselect("Источники", source_labels, key="flt_sources", placeholder="Любые источники")
            st.multiselect("Язык публикации", language_labels, key="flt_languages", placeholder="Любые языки")
        with c2:
            st.multiselect("Страна (определена эвристически)", country_labels, key="flt_countries", placeholder="Любые страны")
            st.multiselect("Срочность", list(URGENCY_LABELS.values()), key="flt_urgencies", placeholder="Любая срочность")

    with st.expander("💼 Тип, услуга, статус, коммерческая ценность", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.multiselect("Тип публикации", type_labels, key="flt_types", placeholder="Все типы (заказы, вакансии, обсуждения…)", help="Коммерческие очереди = только «Коммерческий заказ». Остальные типы помогают отсеивать шум.")
            st.multiselect("Тип задачи", service_labels, key="flt_services", placeholder="Любые задачи")
        with c2:
            st.multiselect("Статус обработки", status_labels, key="flt_statuses", placeholder="Новые, обработанные и архив")
            st.checkbox("Показывать скрытые лиды", key="flt_include_hidden")
        with c3:
            st.checkbox("Только коммерческие заказы", key="flt_only_commercial")
            st.caption("Если статус не выбран: показываются новые, обработанные и архивные; скрытые — только по переключателю.")
        c4, c5 = st.columns(2)
        with c4:
            st.slider("Оценка лида", 0, 100, key="flt_score")
        with c5:
            st.slider("Минимальная вероятность коммерческого заказа, %", 0, 100, step=5, key="flt_probability")
            st.slider("Минимальная выполнимость, %", 0, 100, step=5, key="flt_fit")

    with st.expander("💰 Бюджет, контакт и дата", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.selectbox("Бюджет", list(BUDGET_FILTER_LABELS.values()), key="flt_budget")
            b1, b2 = st.columns(2)
            with b1:
                st.number_input("Бюджет от, ₽ (оценка)", min_value=0.0, value=None, step=1000.0, key="flt_budget_min", placeholder="без ограничения")
            with b2:
                st.number_input("Бюджет до, ₽ (оценка)", min_value=0.0, value=None, step=1000.0, key="flt_budget_max", placeholder="без ограничения")
            st.caption("Фильтр по бюджету учитывает только рубли (без пересчёта других валют); «Без указанного бюджета» — публикации без суммы.")
        with c2:
            st.selectbox("Наличие контакта", list(CONTACT_FILTER_LABELS.values()), key="flt_contact")
        with c3:
            st.selectbox("Дата для периода", ["Дата обнаружения", "Дата публикации"], key="flt_date_field")
            st.selectbox("Период", list(DATE_PERIODS.values()), key="flt_period")
            if st.session_state.get("flt_period") == "Произвольный период":
                d1, d2 = st.columns(2)
                with d1:
                    st.date_input("С даты", key="flt_date_from")
                with d2:
                    st.date_input("По дату", key="flt_date_to")

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        st.selectbox("Сортировка", list(SORT_LABELS.values()), key="flt_sort")
    with c2:
        st.write("")
        apply = st.button("✅ Применить фильтры", type="primary", key="lh_filter_apply", width="stretch")
    with c3:
        st.write("")
        if st.button("♻️ Сбросить фильтры", key="lh_filter_reset", width="stretch"):
            reset_filters()
            st.rerun()

    filters = build_filters_from_state(repo, settings)
    if filters.budget_min_rub is not None and filters.budget_max_rub is not None and filters.budget_min_rub > filters.budget_max_rub:
        st.error("Минимальный бюджет больше максимального — исправьте значения.")
        return
    if filters.date_from and filters.date_to and filters.date_from > filters.date_to:
        st.error("Дата начала периода больше даты окончания — исправьте значения.")
        return
    cards = repo.search_leads(filters)
    if apply:
        log_event(repo, "search", f"Применены фильтры. Найдено лидов: {len(cards)}.")
        set_flash("success", f"Фильтры применены. Найдено лидов: {len(cards)}.")
        st.rerun()
    if not cards:
        empty_state("🎛", "По заданным фильтрам ничего не найдено", "Ослабьте условия или нажмите «Сбросить фильтры». Например, снимите «Только коммерческие заказы» или расширьте период.")
        return
    st.caption(f"Найдено: {len(cards)}")
    with st.expander("⬇️ Экспорт отфильтрованных лидов", expanded=False):
        st.download_button(
            "Скачать CSV", data=build_csv_from_cards(cards), file_name=f"bidloom_filtered_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv", key="lh_download_filtered",
        )
    render_cards(cards, settings, repo, learner, "filters", "flt_page", "filters")


# ---------------------------------------------------------------------------
# Telegram lead card (Telegram-first requirements)
# ---------------------------------------------------------------------------

def tg_flag_badges(card: LeadCard) -> str:
    lt = card.lead_type or LeadType.UNKNOWN.value
    badges: list[str] = []
    if card.budget_stated and (card.budget_min is not None or card.budget_max is not None):
        badges.append('<span class="lh-badge budget">💰 Есть бюджет</span>')
    else:
        badges.append('<span class="lh-badge soft">Бюджет не указан</span>')
    if lt == LeadType.ORDER.value:
        badges.append('<span class="lh-badge ok">🔥 Ищет исполнителя сейчас</span>')
    if lt == LeadType.CLOSED.value:
        badges.append('<span class="lh-badge soft">🔒 Заказ уже закрыт</span>')
    if lt == LeadType.FREE_HELP.value:
        badges.append('<span class="lh-badge warn">🆓 Требуется бесплатная помощь</span>')
    if lt == LeadType.AD.value:
        badges.append('<span class="lh-badge warn">📣 Реклама</span>')
    if lt == LeadType.SPAM.value:
        badges.append('<span class="lh-badge urgent">⚠️ Публикация выглядит сомнительной</span>')
    elif card.red_flags:
        badges.append(f'<span class="lh-badge warn">⚠️ Замечания: {len(card.red_flags)}</span>')
    return "".join(badges)


def render_telegram_card(card: LeadCard, settings: Settings, repo: Database, learner: FeedbackLearner, view: str) -> None:
    with st.container(border=True):
        author = card.author_name or "не раскрыт"
        username = (card.author_username or "").strip().lstrip("@")
        chat = card.community or "Telegram-беседа"
        published = format_dt(card.published_at, fallback="дата не указана")
        discovered = format_dt(card.discovered_at)
        score_label = f"{card.score:.0f}" if card.is_commercial else "—"
        score_sub = "балл" if card.is_commercial else "не заказ"
        st.html(
            f"""
            <div class="lh-head">
              <div class="lh-score {score_css(card)}">{score_label}<small>{score_sub}</small></div>
              <div class="lh-headline">
                <div class="lh-badges">{build_badges(card)}{tg_flag_badges(card)}</div>
                <div class="lh-title">✈️ {esc(truncate(card.title or card.task_summary or 'Сообщение из Telegram', 150))}</div>
                <div class="lh-meta">
                  <span>💬 {esc(chat)}</span>
                  <span>🗓 Опубликовано: {esc(published)}</span>
                  <span>👤 {esc(author)}</span>
                  <span>📥 Найдено: {esc(discovered)}</span>
                </div>
              </div>
            </div>
            """
        )
        ad_text = card.body or card.title or "Текст сообщения недоступен."
        st.html('<div class="lh-section-label">📄 Текст объявления</div>')
        st.html(f'<div class="lh-tg-text">{esc(ad_text[:1800])}{"…" if len(ad_text) > 1800 else ""}</div>')

        if card.budget_stated and (card.budget_min is not None or card.budget_max is not None):
            budget_html = f"<strong>{esc(format_budget(card.budget_min, card.budget_max, card.budget_currency))}</strong>"
            if card.budget_evidence:
                budget_html += f'<div class="lh-evidence">Из текста: «{esc(truncate(card.budget_evidence, 120))}»</div>'
        else:
            budget_html = "не указан"
        category = SERVICE_LABELS.get(card.service_category, card.service_label or "—")
        specialist = esc(card.specialist) if card.specialist else "не указан явно"
        deadline = esc(card.deadline) if card.deadline else "не указан"
        profile = card.author_url or card.contact.profile_url
        profile_html = (
            f'<a class="lh-contact-link" href="{safe_href(profile)}" target="_blank" rel="noopener noreferrer">↗ {esc(truncate(profile or "", 60))}</a>'
            if is_http_url(profile) else '<span class="lh-muted">публичный профиль не указан</span>'
        )
        username_html = (
            f'<a class="lh-contact-link" href="https://t.me/{esc(username)}" target="_blank" rel="noopener noreferrer">@{esc(username)}</a>'
            if username else '<span class="lh-muted">username не указан</span>'
        )
        msg_link_html = (
            f'<a class="lh-contact-link" href="{safe_href(card.url)}" target="_blank" rel="noopener noreferrer">↗ {esc(truncate(card.url, 70))}</a>'
            if is_http_url(card.url) else esc(card.url)
        )
        st.html(
            f"""
            <div class="lh-grid">
              <div class="lh-cell">
                <div class="lh-cell-label">Что требуется</div>
                <div class="lh-cell-value">
                  Тип задачи: <strong>{esc(category)}</strong><br>
                  Услуга: {esc(card.recommended_service or card.service_label or '—')}<br>
                  Кто нужен: {specialist}<br>
                  Бюджет: {budget_html}<br>
                  Срок: {deadline}
                </div>
              </div>
              <div class="lh-cell">
                <div class="lh-cell-label">Беседа, автор и ссылка</div>
                <div class="lh-cell-value">
                  Беседа: <strong>{esc(chat)}</strong><br>
                  Автор: {esc(author)}<br>
                  Username: {username_html}<br>
                  Профиль: {profile_html}<br>
                  Сообщение: {msg_link_html}<br>
                  Опубликовано: {esc(published)}
                </div>
              </div>
              <div class="lh-cell">
                <div class="lh-cell-label">Способ связи</div>
                {render_contact_cell(card)}
              </div>
            </div>
            """
        )
        if card.requirements:
            req_items = "".join(f"<li>{esc(r)}</li>" for r in card.requirements[:6])
            st.html(
                f'<div class="lh-facts" style="margin:4px 0 8px"><div class="lh-box-title">📋 Требования и задачи из текста</div><ul>{req_items}</ul></div>'
            )

        # Buttons row 1: message / profile / copy link / copy username
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.link_button("🔗 Открыть сообщение", card.url, width="stretch")
        with c2:
            if is_http_url(profile):
                st.link_button("👤 Открыть профиль", profile or "#", width="stretch")
            else:
                st.button("👤 Профиль не указан", key=f"lh_tg_no_profile_{view}_{card.id}", disabled=True, width="stretch", help="В исходном сообщении нет публичной ссылки на профиль автора.")
        with c3:
            copy_button(card.url, f"tg_msg_link_{view}_{card.id}", "🔗 Скопировать ссылку")
        with c4:
            if username:
                copy_button(f"@{username}", f"tg_username_{view}_{card.id}", "📋 Скопировать username")
            else:
                copy_disabled("📋 Username не указан", f"lh_tg_no_username_{view}_{card.id}")

        # Buttons row 2: prepare reply / favorite / processed / hide
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            if st.button("✍️ Подготовить ответ", type="primary", key=f"lh_tg_prep_{view}_{card.id}", width="stretch"):
                if not card.is_commercial or card.lead_type != LeadType.ORDER.value:
                    set_flash("warning", "Это не коммерческий заказ — ответ не подготавливается.")
                else:
                    with st.spinner("Генерирую 4 варианта ответа…"):
                        variants = prepare_reply_variants(repo, settings, card.id, use_llm=settings.llm_enabled, overwrite=False)
                    if variants:
                        log_event(repo, "reply", f"Подготовлены варианты ответа для Telegram-лида #{card.id}.", lead_id=card.id)
                        set_flash("success", "Ответ подготовлен: 4 стиля доступны в блоке «AI-ответ» ниже. Проверьте текст — отправка только вручную.")
                    else:
                        set_flash("warning", "Не удалось подготовить ответ.")
                st.rerun()
        with b2:
            fav_label = "⭐ Убрать из избранного" if card.is_favorite else "☆ В избранное"
            if st.button(fav_label, key=f"lh_tg_fav_{view}_{card.id}", width="stretch"):
                new_val = repo.toggle_favorite(card.id)
                log_event(repo, "lead", f"Telegram-лид #{card.id}: {'добавлен в избранное' if new_val else 'убран из избранного'}.", lead_id=card.id)
                set_flash("success", "Добавлено в избранное." if new_val else "Удалено из избранного.")
                st.rerun()
        with b3:
            if card.status == "processed":
                if st.button("↩️ Вернуть в новые", key=f"lh_tg_proc_{view}_{card.id}", width="stretch"):
                    repo.set_status(card.id, LeadStatus.NEW)
                    log_event(repo, "lead", f"Telegram-лид #{card.id} возвращён в новые.", lead_id=card.id)
                    set_flash("info", "Лид возвращён в новые.")
                    st.rerun()
            else:
                if st.button("✅ Отметить обработанным", key=f"lh_tg_proc_{view}_{card.id}", width="stretch"):
                    repo.set_status(card.id, LeadStatus.PROCESSED)
                    log_event(repo, "lead", f"Telegram-лид #{card.id} отмечен обработанным.", lead_id=card.id)
                    set_flash("success", "Лид отмечен как обработанный.")
                    st.rerun()
        with b4:
            if card.status == "hidden":
                if st.button("↩️ Вернуть из скрытых", key=f"lh_tg_hide_{view}_{card.id}", width="stretch"):
                    repo.set_status(card.id, LeadStatus.NEW)
                    set_flash("info", "Лид возвращён в новые.")
                    st.rerun()
            else:
                if st.button("🙈 Скрыть лид", key=f"lh_tg_hide_{view}_{card.id}", width="stretch"):
                    repo.set_status(card.id, LeadStatus.HIDDEN)
                    log_event(repo, "lead", f"Telegram-лид #{card.id} скрыт.", lead_id=card.id)
                    set_flash("info", "Лид скрыт. Вернуть можно в разделе «Фильтры» → «Показывать скрытые лиды».")
                    st.rerun()

        render_reply_block(card, settings, repo, view)
        render_feedback_block(card, repo, learner, view)
        with st.expander("🧠 Почему такой рейтинг", expanded=False):
            explanations = card.score_breakdown.get("explanations", []) if isinstance(card.score_breakdown, dict) else []
            if explanations:
                items = "".join(f"<li>{esc(e)}</li>" for e in explanations)
                st.html(f'<ul style="margin:0;padding-left:18px;font-size:.83rem;line-height:1.55;color:#d5e1f2">{items}</ul>')
            if card.reasoning:
                st.caption(card.reasoning)
            st.caption(
                f"Анализатор: {card.analyzer} · уверенность: {card.confidence:.2f} · база: {card.base_score:.1f} · "
                f"обратная связь: {card.feedback_adjustment:+.1f} → итог: {card.score:.1f}. "
                "Порог: 90+ очень перспективный, 75–89 перспективный, 50–74 требует проверки, <50 низкий приоритет. "
                "Оценка — эвристическая, проверяйте исходный текст."
            )
        with st.expander("✓ Факты, ≈ предположения и замечания", expanded=False):
            facts = card.facts[:7] or ["Факты не выделены."]
            assumptions = card.assumptions[:7]
            facts_html = "".join(f"<li>{esc(item)}</li>" for item in facts)
            assumptions_html = "".join(f"<li>{esc(item)}</li>" for item in assumptions) if assumptions else "<li>Предположений нет.</li>"
            flags_html = ""
            if card.red_flags:
                flags_html = '<div class="lh-flags"><strong>⚠️ Замечания:</strong> ' + "; ".join(esc(f) for f in card.red_flags[:4]) + "</div>"
            st.html(
                f'<div class="lh-two"><div class="lh-facts"><div class="lh-box-title">✓ Факты из сообщения</div><ul>{facts_html}</ul></div>'
                f'<div class="lh-assume"><div class="lh-box-title">≈ Предположения</div><ul>{assumptions_html}</ul></div></div>{flags_html}'
            )
        if len(ad_text) > 1800:
            with st.expander("📄 Полный текст сообщения", expanded=False):
                st.text(ad_text[:6000] + ("…" if len(ad_text) > 6000 else ""))


# ---------------------------------------------------------------------------
# Telegram leads page (Telegram-first: budget priority, fresh, sortable)
# ---------------------------------------------------------------------------

def render_telegram_leads_page(settings: Settings, repo: Database, learner: FeedbackLearner) -> None:
    section_head(
        "telegram",
        "Telegram-заказы по правилам v4: только русскоязычные и англоязычные публикации, только бюджет в ₽ или $ (или без суммы) и только объявления с реальным прямым контактом автора. "
        "Сортировка по бюджету: сначала рубли, затем доллары, без пересчёта валют. Публикации на других языках, в других валютах и без прямого контакта в этот список не попадают.",
    )
    min_score = float(settings.telegram_min_lead_score)
    c1, c2, c3, c4 = st.columns([2.3, 1.5, 1, 0.9])
    with c1:
        query = st.text_input("Поиск по Telegram-заказам", placeholder="Слова или фразы в кавычках…", key="lh_tg_list_q", label_visibility="collapsed")
    with c2:
        tg_sorts = {"score": SORT_LABELS["score"], "budget": SORT_LABELS["budget"], "published": SORT_LABELS["published"], "date": SORT_LABELS["date"]}
        sort_label = st.selectbox("Сортировка", list(tg_sorts.values()), key="lh_tg_list_sort", label_visibility="collapsed")
    with c3:
        budget_only = st.toggle("💰 Есть бюджет", value=False, key="lh_tg_list_budget")
    with c4:
        if st.button("🔄 Обновить", key="lh_tg_list_refresh", width="stretch"):
            st.rerun()
    sort_key = next(k for k, v in tg_sorts.items() if v == sort_label)
    f1, f2 = st.columns([1.4, 2.9])
    with f1:
        period = st.selectbox("Период", list(TG_LIST_PERIODS.keys()), index=2, key="lh_tg_list_period", label_visibility="collapsed")
    with f2:
        st.caption(f"Только прямой контакт · только RU/EN · RUB/USD или без бюджета · порог рейтинга ≥ {min_score:.0f}. Показаны заказы не скрытые и не в архиве.")
    period_days = TG_LIST_PERIODS.get(period, 7)
    filters = LeadFilters(
        query=query,
        sources=["telegram"],
        lead_types=[LeadType.ORDER.value],
        budget="stated" if budget_only else "any",
        min_score=min_score,
        sort=sort_key,
        only_ru_en=True,
        include_unsupported_currency=False,
        contact_group="direct",
        include_limited_sources=False,
        fresh_days=period_days,
        include_noncommercial=False,
        include_hidden=False,
        include_archived=False,
    )
    cards = repo.search_leads(filters)
    if not cards:
        if query.strip():
            empty_state("🔎", "Ничего не найдено", "Измените запрос или выберите период/выключите «Есть бюджет».")
        else:
            details = [
                "1. Откройте раздел «📡 Telegram-источники» и добавьте публичные каналы/группы.",
                "2. На вкладке «🔐 Подключение Telegram» укажите API ID/HASH и войдите по коду (или используйте публичное веб-превью публичных каналов).",
                "3. Запустите «▶️ Запустить мониторинг» или «📚 Поиск по истории/новым».",
                "4. В этот список попадают только свежие RU/EN-заказы в RUB/USD (или без бюджета) с прямым контактом автора. Остальные видны в «Нет прямого контакта» и «Старые публикации».",
            ]
            empty_state("✈️", "Telegram-заказов пока нет", "<br>".join(details))
        return
    st.caption(f"Найдено Telegram-заказов: {len(cards)}")
    render_cards(cards, settings, repo, learner, "telegram", "lh_page_telegram", "list_telegram")


# ---------------------------------------------------------------------------
# Telegram sources page: connection, sources, keyword dictionary, settings, discovery
# ---------------------------------------------------------------------------

def _tg_source_status(source) -> tuple[str, str]:
    if not source.enabled:
        return "⚫", "выключен"
    return TG_STATUS_LABELS.get(source.source_status, ("⚪", source.source_status or "—"))


def _render_tg_connection_tab(service: TelegramService, repo: Database, settings: Settings) -> None:
    local = service.local_status()
    panel_title("🔐 Подключение официального Telegram API (Telethon)")
    st.caption(
        "Используется официальный API Telegram через Telethon: ваши API ID/HASH и вход по коду. Ключи хранятся только в локальном .env, "
        "сессия — в локальном файле вне EXE и вне БД; значения не показываются и не логируются. Приложение не вступает в чаты, "
        "не использует приватные invite-ссылки для входа и не обходит ограничения Telegram."
    )
    live = st.session_state.get("lh_tg_live_status")
    cards = [
        ("API ID", "задан" if local["api_id_set"] else "не задан"),
        ("API HASH", "задан" if local["api_hash_set"] else "не задан"),
        ("Файл сессии", "создан" if local["session_exists"] else "нет"),
        ("Аккаунт", ("подключён" if live.get("authorized") else "не подтверждён") if live else ("не проверен" if local["configured"] and local["session_exists"] else "не подключён")),
    ]
    st.html(
        '<div class="stat-grid" style="grid-template-columns:repeat(4,minmax(0,1fr))">'
        + "".join(f'<div class="stat-card"><div class="stat-label">{esc(a)}</div><div class="stat-value" style="font-size:1.15rem">{esc(b)}</div></div>' for a, b in cards)
        + "</div>"
    )
    st.caption(f"Файл сессии: `{local['session_path']}` · Файл настроек: `{local['env_path']}`")

    with st.form("lh_tg_api_form"):
        st.markdown("**Шаг 1. API-ключи** — получите на https://my.telegram.org → API development tools")
        a, b = st.columns(2)
        api_id = a.text_input("TELEGRAM_API_ID", value=str(settings.telegram_api_id or "") if settings.telegram_api_id else "", placeholder="например, 1234567", key="tg_api_id_input")
        api_hash = b.text_input("TELEGRAM_API_HASH", type="password", placeholder="текущее значение не отображается", key="tg_api_hash_input")
        c, d = st.columns(2)
        phone = c.text_input("TELEGRAM_PHONE", value=settings.telegram_phone or "", placeholder="+79991234567", key="tg_phone_input")
        d.caption("Номер нужен только для входа по коду. Пустое поле не затирает сохранённое значение.")
        save_creds = st.form_submit_button("💾 Сохранить API-ключи в .env", type="primary")
    if save_creds:
        try:
            saved: list[str] = []
            if api_id.strip():
                if not api_id.strip().isdigit():
                    raise ValueError("TELEGRAM_API_ID должен быть числом.")
                write_env_value("TELEGRAM_API_ID", api_id.strip())
                saved.append("TELEGRAM_API_ID")
            if api_hash.strip():
                write_env_value("TELEGRAM_API_HASH", api_hash.strip())
                saved.append("TELEGRAM_API_HASH")
            if phone.strip():
                write_env_value("TELEGRAM_PHONE", phone.strip())
                saved.append("TELEGRAM_PHONE")
            get_settings.cache_clear()
            if saved:
                log_event(repo, "settings", f"Сохранены ключи Telegram в .env: {', '.join(saved)}.")
                set_flash("success", f"Сохранено в .env: {', '.join(saved)}. Значения не показываются и не логируются.")
            else:
                set_flash("info", "Поля пусты — изменения не вносились.")
        except Exception as exc:
            log_event(repo, "settings", f"Ошибка сохранения ключей Telegram: {type(exc).__name__}", level="error")
            set_flash("error", f"Не удалось сохранить: {exc}")
        st.rerun()

    st.markdown("**Проверка статуса подключения**")
    if st.button("🔄 Проверить статус Telegram", key="tg_check_status_btn"):
        with st.spinner("Проверяю связь с Telegram… (при недоступной сети может занять до 40 секунд)"):
            st.session_state["lh_tg_live_status"] = service.connection_status()
        st.session_state["lh_tg_live_status_at"] = datetime.now().strftime("%d.%m.%Y %H:%M:%S")
        log_event(repo, "telegram", "Выполнена проверка статуса подключения Telegram.")
        st.rerun()
    live = st.session_state.get("lh_tg_live_status")
    if live:
        if live.get("authorized") and live.get("user"):
            u = live["user"]
            st.success(f"✅ Подключено: {u.get('display_name')} (@{u.get('username') or '—'}). Проверено: {st.session_state.get('lh_tg_live_status_at', '—')}")
        else:
            st.warning(f"⚠️ {live.get('error') or 'Аккаунт не авторизован.'}")
    else:
        st.caption("Показывается только локальное состояние файлов. Нажмите кнопку, чтобы выполнить реальную проверку через официальный API.")

    st.markdown("**Шаг 2. Запрос кода**")
    login_phone = st.session_state.get("lh_tg_login_phone") or (settings.telegram_phone or "")
    with st.form("lh_tg_send_code_form"):
        ph = st.text_input("Номер телефона для входа", value=login_phone, placeholder="+79991234567", key="tg_login_phone_input")
        send = st.form_submit_button("📨 Запросить код в Telegram")
    if send:
        try:
            res = service.send_code(ph)
            if res.get("already_authorized"):
                u = res.get("user") or {}
                st.session_state["lh_tg_login_phone"] = ""
                set_flash("success", f"Аккаунт уже авторизован: {u.get('display_name', 'Telegram')}. Повторный код не нужен.")
            elif res.get("sent"):
                st.session_state["lh_tg_login_phone"] = ph.strip()
                set_flash("success", "Код подтверждения отправлен в Telegram (в официальное приложение или SMS). Введите его в шаге 3.")
            log_event(repo, "telegram", "Запрошен код входа в Telegram.")
        except Exception as exc:
            log_event(repo, "telegram", f"Не удалось запросить код Telegram: {truncate(str(exc), 240)}", level="error")
            set_flash("error", f"Не удалось запросить код: {exc}")
        st.rerun()

    st.markdown("**Шаг 3. Подтверждение входа**")
    with st.form("lh_tg_sign_in_form"):
        code = st.text_input("Код из Telegram", placeholder="например, 12345", key="tg_login_code")
        password = st.text_input("Облачный пароль (только при двухфакторной защите)", type="password", placeholder="необязательно", key="tg_login_password")
        sign = st.form_submit_button("✅ Подтвердить вход", type="primary")
    if sign:
        try:
            res = service.sign_in(code, phone=st.session_state.get("lh_tg_login_phone") or None, password=password or None)
            if res.get("needs_password"):
                set_flash("warning", "У аккаунта включена двухфакторная защита. Введите облачный пароль и подтвердите вход снова.")
            elif res.get("authorized"):
                u = res.get("user") or {}
                st.session_state["lh_tg_login_phone"] = ""
                st.session_state.pop("lh_tg_live_status", None)
                set_flash("success", f"Вход выполнен: {u.get('display_name', 'Telegram')} (@{u.get('username') or '—'}). Сессия сохранена локально.")
                log_event(repo, "telegram", f"Выполнен вход в Telegram: @{u.get('username') or '—'}.")
        except Exception as exc:
            log_event(repo, "telegram", f"Ошибка входа в Telegram: {truncate(str(exc), 240)}", level="error")
            set_flash("error", f"Не удалось войти: {exc}")
        st.rerun()

    if st.button("✖️ Отменить незавершённый вход", key="tg_cancel_login"):
        service.cancel_login()
        st.session_state["lh_tg_login_phone"] = ""
        set_flash("info", "Незавершённый вход отменён.")
        st.rerun()

    st.markdown("**Отключение аккаунта**")
    confirm_logout = st.checkbox("Подтверждаю выход из аккаунта и удаление локальной сессии Telegram", key="tg_logout_confirm")
    if st.button("🚪 Отключить аккаунт (выйти)", disabled=not confirm_logout, key="tg_logout_btn"):
        res = service.logout()
        st.session_state.pop("lh_tg_live_status", None)
        message = "Аккаунт отключён, локальная сессия удалена." + (f" Замечание: {res.get('warning')}" if res.get("warning") else "")
        log_event(repo, "telegram", "Аккаунт Telegram отключён, локальная сессия удалена.")
        set_flash("success" if not res.get("warning") else "warning", message)
        st.rerun()
    st.caption("После отключения можно снова выполнить вход по коду (повторное подключение). Сессия хранится в файле из строки «Файл сессии» выше — вне EXE и вне базы данных.")


def _render_tg_sources_tab(service: TelegramService, store: TelegramSourceStore, repo: Database, settings: Settings, monitor: TelegramMonitorJob) -> None:
    status = monitor.status()
    running = bool(status["running"])
    job_mgr = get_job_manager()
    with st.container(border=True):
        panel_title("📡 Мониторинг новых сообщений")
        c1, c2, c3, c4 = st.columns([1.05, 0.9, 1.35, 1.5])
        with c1:
            if st.button("▶️ Запустить мониторинг", type="primary", disabled=running, key="tg_mon_start", width="stretch"):
                ok, message = monitor.start(notify=True)
                set_flash("success" if ok else "warning", message)
                log_event(repo, "telegram", message, level="info" if ok else "warning")
                st.rerun()
        with c2:
            if st.button("⏹ Остановить", disabled=not running, key="tg_mon_stop", width="stretch"):
                ok, message = monitor.request_stop()
                set_flash("warning" if ok else "info", message)
                st.rerun()
        with c3:
            if st.button("📚 Поиск по истории/новым (в фоне)", key="tg_history_job", width="stretch", disabled=job_mgr.is_running()):
                ok, message = job_mgr.start(source_keys=["telegram"], notify=True)
                set_flash("success" if ok else "warning", message)
                st.rerun()
        with c4:
            state = "🟢 мониторинг работает" if running else "⚪ мониторинг остановлен"
            last_cycle = format_dt(status.get("last_cycle_at"), fallback="ещё не было")
            st.html(
                f'<div class="lh-source-item"><span class="name">{state}</span><div class="state">Циклов: {status["cycles"]} · ошибок: {status["failures"]} · '
                f'последний цикл: {esc(last_cycle)} · интервал: {settings.telegram_check_interval_minutes} мин.</div></div>'
            )
        if status.get("last_summary"):
            st.caption("Последний цикл: " + truncate(status["last_summary"].replace("\n", " · "), 420))
        if job_mgr.status().get("running") and "telegram" in (job_mgr.status().get("source_keys") or []):
            st.caption("⏳ Фоновый поиск по Telegram выполняется… Статус — на «Главной панели».")
        st.caption("Мониторинг опрашивает включённые источники каждые N минут и забирает только новые сообщения (last_message_id + журнал обработанных). При FloodWait обработка приостанавливается, ограничение не обходится.")

    panel_title("➕ Добавить Telegram-источник")
    st.caption("Поддерживаются: @username, https://t.me/channel_name, https://t.me/channel_name/123, https://t.me/c/3134541288/15925, https://t.me/+invite_link. Для чтения нужен доступ аккаунта (свой публичный канал/группа или чат, где вы состоите).")
    with st.form("lh_tg_add_source_form"):
        a, b, c = st.columns([2.6, 1.6, 1])
        value = a.text_input("Ссылка или username", placeholder="https://t.me/channel_name или @username", key="tg_add_source_value", label_visibility="collapsed")
        title = b.text_input("Название (необязательно)", placeholder="Название для списка", key="tg_add_source_title", label_visibility="collapsed")
        kind_label = c.selectbox("Тип", ["Авто", "Канал", "Группа"], key="tg_add_source_kind", label_visibility="collapsed")
        add_btn = st.form_submit_button("➕ Добавить источник", type="primary")
    if add_btn:
        kind = {"Канал": "channel", "Группа": "group"}.get(kind_label, "unknown")
        try:
            src = service.add_source_from_input(value, title=title.strip(), kind=kind)
            log_event(repo, "settings", f"Добавлен Telegram-источник: {src.display_name}.")
            set_flash("success", f"Источник добавлен: {src.display_name}. Нажмите «Проверить доступ и чтение», чтобы убедиться, что сообщения читаются.")
        except Exception as exc:
            set_flash("error", str(exc))
        st.rerun()

    with st.expander("📥 Импорт списка источников из TXT или CSV", expanded=False):
        st.caption("TXT: по одному username или ссылке в строке (можно «ссылка, название»). CSV: колонки link/username/url и при желании name/title; строка заголовка распознаётся автоматически. Дубликаты пропускаются, приватные invite-ссылки добавляются, но читаются только если аккаунт уже состоит в беседе.")
        uploaded = st.file_uploader("Файл TXT или CSV", type=["txt", "csv"], key="tg_import_upload")
        if st.button("📥 Импортировать", key="tg_import_btn", disabled=uploaded is None):
            try:
                summary = service.import_sources(uploaded.getvalue(), uploaded.name)
                log_event(repo, "settings", f"Импорт Telegram-источников из {uploaded.name}: добавлено {len(summary['added'])}, пропущено {len(summary['skipped'])}, ошибок {len(summary['errors'])}.")
                text = f"Добавлено: {len(summary['added'])} · пропущено (дубли): {len(summary['skipped'])} · ошибок: {len(summary['errors'])}."
                if summary["errors"]:
                    set_flash("warning", text + " Первые ошибки: " + "; ".join(summary["errors"][:3]))
                else:
                    set_flash("success", text)
            except Exception as exc:
                set_flash("error", f"Не удалось импортировать: {exc}")
            st.rerun()

    with st.expander("🔗 Проверить ссылку на сообщение (t.me/…, t.me/c/…, t.me/+…)", expanded=False):
        st.caption("Приложение проверит, доступно ли сообщение/беседа авторизованному аккаунту. Доступ проверяется только официальным API и не обходится. Если ссылка ведёт на доступное сообщение, беседу можно сразу добавить в источники.")
        with st.form("lh_tg_check_link_form"):
            link_input = st.text_input("Ссылка", placeholder="https://t.me/channel_name/123 или https://t.me/c/3134541288/15925", key="tg_check_link_input")
            check_link_btn = st.form_submit_button("🔍 Проверить ссылку")
        if check_link_btn:
            parsed = parse_telegram_link(link_input)
            if not parsed.is_valid:
                st.session_state["lh_tg_link_check"] = {"valid": False, "error": parsed.error, "input": link_input}
            else:
                with st.spinner("Проверяю ссылку через Telegram…"):
                    st.session_state["lh_tg_link_check"] = service.check_link(link_input, limit=3)
            log_event(repo, "telegram", f"Проверка Telegram-ссылки: {truncate(link_input, 120)}.")
            st.rerun()
        lc = st.session_state.get("lh_tg_link_check")
        if lc:
            if not lc.get("valid"):
                st.error(f"Некорректная ссылка: {lc.get('error')}")
            else:
                info = lc.get("info") or {}
                if lc.get("accessible"):
                    rel = lc.get("relevance_score")
                    rel_text = f" · релевантность выборки: {rel * 100:.0f}%" if rel is not None else ""
                    st.success(
                        f"🟢 Беседа доступна: «{info.get('title') or info.get('username') or '—'}» · тип: {info.get('kind')} · "
                        f"@{info.get('username') or '—'}{rel_text}."
                    )
                    if lc.get("quality"):
                        st.caption(quality_caption(lc.get("quality")))
                    if info.get("message_text"):
                        st.html(f'<div class="lh-tg-text">{esc(truncate(info["message_text"], 1200))}</div>')
                    for sm in (lc.get("sample") or [])[:3]:
                        if sm.get("text") and sm.get("text") != info.get("message_text"):
                            st.caption(f"• {truncate(sm['text'].replace(chr(10), ' '), 200)}")
                    if lc.get("already_added"):
                        st.caption("Эта беседа уже есть в списке источников.")
                    elif lc.get("can_add"):
                        if st.button("➕ Добавить эту беседу в источники", key="tg_add_checked_link", type="primary"):
                            try:
                                added = service.add_resolved_source(info)
                                log_event(repo, "settings", f"Добавлен Telegram-источник по ссылке: {added.display_name}.")
                                set_flash("success", f"Беседа «{added.display_name}» добавлена в источники.")
                                st.session_state.pop("lh_tg_link_check", None)
                            except Exception as exc:
                                set_flash("error", f"Не удалось добавить: {exc}")
                            st.rerun()
                    else:
                        reason = _add_block_reason(lc)
                        st.caption("Эту беседу нельзя добавить автоматически" + (f": {reason}." if reason else " (недостаточно данных)."))
                else:
                    st.error(f"🔒 {lc.get('error') or 'Беседа недоступна.'}")

    panel_title("📋 Список Telegram-источников")
    sources = store.list_sources()
    if not sources:
        empty_state(
            "📡", "Telegram-источники не добавлены",
            "Добавьте публичный канал или публичную группу по @username или ссылке выше — или импортируйте список TXT/CSV. "
            "Приложение читает только беседы, к которым у подключённого аккаунта есть законный доступ.",
        )
        return
    st.caption("«Проверить доступ и чтение» выполняет реальный запрос через официальный API (или публичное веб-превью канала без Telethon) и сохраняет дату проверки, статус, релевантность и ошибку.")
    for source in sources:
        icon, label = _tg_source_status(source)
        with st.container(border=True):
            c1, c2 = st.columns([3.2, 1.4])
            with c1:
                kind_text = source.kind_label
                handle = f"@{source.username}" if source.username else (f"t.me/c/{source.internal_id}" if source.internal_id else (f"t.me/+{source.invite_hash}" if source.invite_hash else "—"))
                last_check = format_dt(source.last_check_at, fallback="не проверялся")
                last_ok = format_dt(source.last_success_at, fallback="ещё не было")
                rel_text = f" · релевантность {source.relevance_score * 100:.0f}%" if source.relevance_score is not None else ""
                err_html = f'<div class="lh-flags" style="margin-top:6px">⚠️ {esc(truncate(source.last_error, 400))}</div>' if source.last_error else ""
                st.html(
                    f'<div class="lh-title" style="margin-top:0">{icon} {esc(source.display_name)} '
                    f'<span class="lh-muted" style="font-weight:500">· {esc(kind_text)} · {esc(handle)}</span></div>'
                    f'<div class="lh-meta"><span>Статус: <strong>{icon} {esc(label)}</strong></span>'
                    f'<span>Последняя проверка: {esc(last_check)}</span><span>Последняя успешная: {esc(last_ok)}</span>'
                    f'<span>Обработано сообщений: {source.processed_messages}</span><span>Найдено кандидатов: {source.matched_messages}</span>'
                    f'<span>{esc(rel_text.strip(" ·"))}</span></div>{err_html}'
                )
                if source.link:
                    st.caption(f"Ссылка: {source.link} · добавлен {format_dt(source.added_at)}")
            with c2:
                enabled = st.toggle("Включён", value=source.enabled, key=f"tg_src_en_{source.id}", on_change=_make_tg_source_toggle(store, repo, source.id))
                if st.button("🔌 Проверить доступ и чтение", key=f"tg_src_check_{source.id}", width="stretch"):
                    with st.spinner(f"Проверяю {source.display_name}…"):
                        res = service.check_source(source.id, limit=3)
                    if res.get("ok"):
                        rel = res.get("relevance_score")
                        rel_text = f" Релевантность выборки: {rel * 100:.0f}%." if rel is not None else ""
                        log_event(repo, "source_check", f"Telegram-источник {source.display_name}: доступен ({res.get('via')}), сообщений {res.get('messages_checked')}.{rel_text}", level="info")
                        quality_text = quality_caption(res.get("quality"))
                        set_flash("success", f"🟢 {res.get('title') or source.display_name}: доступ и чтение подтверждены ({'Telethon' if res.get('via') == 'telethon' else 'публичное веб-превью'}). Прочитано сообщений: {res.get('messages_checked')}.{rel_text}" + (f" {quality_text}." if quality_text else ""))
                    else:
                        log_event(repo, "source_check", f"Telegram-источник {source.display_name}: {res.get('status')} — {truncate(res.get('error') or '', 240)}", level="error")
                        set_flash("error", f"🔴 {res.get('error') or 'Источник недоступен.'}")
                    st.rerun()
                if st.button("🕘 Сканировать историю", key=f"tg_src_history_{source.id}", width="stretch"):
                    days = max(1, int(settings.telegram_history_days))
                    with st.spinner(f"Сканирую историю {source.display_name} за {days} дн. …"):
                        try:
                            out = service.history_scan(source.id, days=days, limit=settings.telegram_limit_per_source, notify=False)
                            set_flash("success", "История обработана: " + truncate(out["summary"].replace("\n", " · "), 420))
                            log_event(repo, "telegram", f"Сканирование истории Telegram-источника {source.display_name}: {truncate(out['summary'].replace(chr(10), ' · '), 300)}.")
                        except Exception as exc:
                            log_event(repo, "telegram", f"Ошибка сканирования истории {source.display_name}: {truncate(str(exc), 240)}", level="error")
                            set_flash("error", f"Не удалось просканировать историю: {exc}")
                    st.rerun()
                with st.expander("Другие действия", expanded=False):
                    if st.button("♻️ Сбросить прогресс сообщений", key=f"tg_src_reset_{source.id}", width="stretch"):
                        store.reset_progress(source.id)
                        log_event(repo, "settings", f"Сброшен прогресс обработанных сообщений Telegram-источника {source.display_name}.")
                        set_flash("info", "Прогресс сброшен: при следующем сканировании история будет прочитана заново (дубликаты отсеются общей дедупликацией).")
                        st.rerun()
                    if st.button("🗑 Удалить источник", key=f"tg_src_del_{source.id}", width="stretch"):
                        store.remove_source(source.id)
                        log_event(repo, "settings", f"Удалён Telegram-источник {source.display_name}.")
                        set_flash("info", f"Источник «{source.display_name}» удалён. Уже найденные лиды остались в базе.")
                        st.rerun()


def _make_tg_source_toggle(store: TelegramSourceStore, repo: Database, source_id: int):
    def _cb() -> None:
        value = bool(st.session_state.get(f"tg_src_en_{source_id}", True))
        try:
            store.set_enabled(source_id, value)
            log_event(repo, "settings", f"Telegram-источник #{source_id}: {'включён' if value else 'выключен'}.")
            set_flash("success", f"Источник {'включён' if value else 'выключен (временно)'}.")
        except Exception as exc:
            set_flash("error", f"Не удалось сохранить: {exc}")
    return _cb


def _render_tg_keywords_tab(repo: Database) -> None:
    ensure_default_keywords(repo)
    keywords = list_keywords(repo)
    hashtags = sum(1 for k in keywords if k["kind"] == "hashtag")
    phrases = sum(1 for k in keywords if k["kind"] == "phrase")
    enabled_count = sum(1 for k in keywords if k["enabled"])
    panel_title("🔎 Словарь поиска: хэштеги и фразы")
    st.caption(
        f"Хэштегов: {hashtags} · фраз: {phrases} · включено: {enabled_count}. Сообщение из Telegram проходит предварительный фильтр, если совпадает "
        "с включённым хэштегом/фразой ИЛИ анализатор видит в нём коммерческий запрос/бюджет. Словарь редактируется здесь без изменения кода и применяется "
        "к следующему сканированию."
    )
    with st.form("lh_tg_kw_add"):
        c1, c2, c3 = st.columns([3, 1.3, 1])
        value = c1.text_input("Новое слово", key="tg_kw_new", label_visibility="collapsed", placeholder="#новыйхэштег или фраза, например «нужен верстальщик»")
        kind_label = c2.selectbox("Тип", ["Авто", "Хэштег", "Фраза"], key="tg_kw_kind", label_visibility="collapsed")
        add = c3.form_submit_button("➕ Добавить", width="stretch")
    if add:
        try:
            kind = {"Авто": None, "Хэштег": "hashtag", "Фраза": "phrase"}[kind_label]
            item = add_keyword(repo, value, kind=kind)
            log_event(repo, "settings", f"Добавлено ключевое слово Telegram: {item['value']}.")
            set_flash("success", f"Добавлено: {item['value']}.")
        except Exception as exc:
            set_flash("error", f"Не удалось добавить: {exc}")
        st.rerun()
    with st.expander("➕ Добавить несколько слов сразу (по одному в строке)", expanded=False):
        with st.form("lh_tg_kw_bulk"):
            bulk = st.text_area("Список", height=120, key="tg_kw_bulk", placeholder="#ищу\n#нуженбот\nнужен верстальщик")
            bulk_add = st.form_submit_button("Добавить все")
        if bulk_add:
            added = 0
            errors: list[str] = []
            for line in (bulk or "").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    add_keyword(repo, line)
                    added += 1
                except Exception as exc:
                    errors.append(f"{line}: {exc}")
            log_event(repo, "settings", f"Массовое добавление слов в словарь Telegram: добавлено {added}, ошибок {len(errors)}.")
            if added and not errors:
                set_flash("success", f"Добавлено: {added}.")
            elif added:
                set_flash("warning", f"Добавлено: {added}. Ошибки: {'; '.join(errors[:3])}")
            else:
                set_flash("error", "Ничего не добавлено: " + "; ".join(errors[:3]))
            st.rerun()

    f1, f2, f3, f4 = st.columns([2.2, 1.2, 1.1, 1.2])
    with f1:
        search = st.text_input("Фильтр по словарю", placeholder="Найти слово…", key="tg_kw_search", label_visibility="collapsed")
    with f2:
        kind_filter = st.selectbox("Тип", ["Все", "Хэштеги", "Фразы"], key="tg_kw_filter_kind", label_visibility="collapsed")
    with f3:
        only_enabled = st.toggle("Только включённые", value=False, key="tg_kw_only_enabled")
    with f4:
        if st.button("♻️ Вернуть стандартные", key="tg_kw_restore", width="stretch"):
            added = restore_default_keywords(repo)
            log_event(repo, "settings", f"Восстановлены стандартные ключевые слова Telegram (добавлено {added}).")
            set_flash("info", f"Стандартный словарь восстановлен: добавлено {added} недостающих слов.")
            st.rerun()
    filtered = [
        k for k in keywords
        if (not search.strip() or search.strip().lower().replace("ё", "е") in k["value"].lower().replace("ё", "е"))
        and (kind_filter == "Все" or (kind_filter == "Хэштеги" and k["kind"] == "hashtag") or (kind_filter == "Фразы" and k["kind"] == "phrase"))
        and (not only_enabled or k["enabled"])
    ]
    per_page = 15
    total_pages = max(1, (len(filtered) + per_page - 1) // per_page)
    page = min(max(1, int(st.session_state.get("tg_kw_page", 1))), total_pages)
    start = (page - 1) * per_page
    if filtered:
        st.caption(f"Показано {start + 1}–{min(start + per_page, len(filtered))} из {len(filtered)}")
    for kw in filtered[start:start + per_page]:
        c1, c2, c3, c4 = st.columns([4, 1, 1, 1])
        c1.markdown(f"{'#️⃣' if kw['kind'] == 'hashtag' else '🔤'} `{kw['value']}`" + ("" if kw["enabled"] else " · выключено"))
        c2.caption("хэштег" if kw["kind"] == "hashtag" else "фраза")

        def _kw_cb(kid: int = kw["id"]) -> None:
            set_keyword_enabled(repo, kid, bool(st.session_state.get(f"tg_kw_en_{kid}", True)))

        with c3:
            st.toggle("Вкл", value=kw["enabled"], key=f"tg_kw_en_{kw['id']}", on_change=_kw_cb, label_visibility="collapsed")
        with c4:
            if st.button("Удалить", key=f"tg_kw_del_{kw['id']}", width="stretch"):
                remove_keyword(repo, kw["id"])
                log_event(repo, "settings", f"Удалено ключевое слово Telegram: {kw['value']}.")
                set_flash("info", f"Удалено: {kw['value']}.")
                st.rerun()
    if not filtered:
        st.caption("По фильтру ничего не найдено.")
    if total_pages > 1:
        p1, p2, p3 = st.columns([1, 2, 1])
        with p1:
            if st.button("← Назад", disabled=page <= 1, key="tg_kw_prev", width="stretch"):
                st.session_state["tg_kw_page"] = page - 1
                st.rerun()
        with p2:
            st.html(f'<div style="text-align:center;color:#8ea3c2;font-size:.84rem;padding-top:8px">Страница {page} из {total_pages}</div>')
        with p3:
            if st.button("Вперёд →", disabled=page >= total_pages, key="tg_kw_next", width="stretch"):
                st.session_state["tg_kw_page"] = page + 1
                st.rerun()


def _render_tg_search_settings_tab(repo: Database, settings: Settings) -> None:
    panel_title("⚙️ Настройки поиска и мониторинга Telegram")
    st.caption("Параметры определяют, за какой период читается история, как часто проверяются новые сообщения, сколько сообщений брать с источника за проход и с каким минимальным рейтингом показывать Telegram-лиды. Сохраняются в SQLite и применяются при следующем сканировании/цикле мониторинга.")
    with st.form("lh_tg_settings_form"):
        c1, c2 = st.columns(2)
        days = c1.number_input("Период анализа истории, дней", min_value=1, max_value=365, value=int(settings.telegram_history_days), step=1, key="tg_set_days")
        interval = c2.number_input("Частота проверки новых сообщений, минут", min_value=1, max_value=1440, value=int(settings.telegram_check_interval_minutes), step=1, key="tg_set_interval")
        c3, c4 = st.columns(2)
        limit = c3.number_input("Максимум сообщений с источника за проход", min_value=10, max_value=1000, value=int(settings.telegram_limit_per_source), step=10, key="tg_set_limit")
        min_lead = c4.number_input("Минимальный рейтинг Telegram-лида для показа", min_value=0.0, max_value=100.0, value=float(settings.telegram_min_lead_score), step=1.0, key="tg_set_min_lead")
        st.caption("Telegram ограничивает частоту запросов. Не ставьте слишком маленький интервал и большие лимиты: при FloodWait обработка корректно приостанавливается. Рекомендуемый интервал — 10–30 минут.")
        save = st.form_submit_button("💾 Сохранить настройки поиска", type="primary")
    if save:
        try:
            save_config_overrides(repo, {
                "telegram_history_days": int(days), "telegram_check_interval_minutes": int(interval),
                "telegram_limit_per_source": int(limit), "telegram_min_lead_score": float(min_lead),
            })
            log_event(repo, "settings", "Сохранены настройки поиска Telegram.")
            set_flash("success", "Настройки Telegram сохранены и применятся при следующем сканировании/цикле мониторинга.")
        except Exception as exc:
            set_flash("error", f"Не удалось сохранить: {exc}")
        st.rerun()

    panel_title("ℹ️ Как работают режимы")
    st.html(
        """
        <div class="lh-facts"><ul style="margin:0;padding-left:18px;line-height:1.7;font-size:.86rem">
          <li><b>Первичный поиск по истории:</b> для источника, который ещё не сканировался, читаются сообщения за «Период анализа истории» (в пределах лимита).</li>
          <li><b>Мониторинг новых сообщений:</b> фоновый цикл каждые N минут запрашивает только сообщения новее последнего обработанного (last_message_id).</li>
          <li><b>Без повторной загрузки:</b> каждое сообщение фиксируется в журнале обработанных (SQLite); повторный проход не создаёт дубликатов.</li>
          <li><b>Какие источники и слова:</b> включённые источники переключаются на вкладке «📡 Источники», словарь — на вкладке «🔎 Словарь поиска».</li>
          <li><b>FloodWait и лимиты:</b> при ограничении Telegram обработка приостанавливается на требуемое время; обход ограничений не выполняется.</li>
        </ul></div>
        """
    )


def _render_tg_discovery_tab(service: TelegramService, store: TelegramSourceStore, repo: Database, settings: Settings) -> None:
    panel_title("🧭 Поиск новых публичных источников")
    st.info(
        "Telegram не предоставляет универсального доступа ко всем чатам и сообщениям. Кандидаты собираются только из открытых источников: "
        "упоминаний в уже сохранённых сообщениях, публичного веб-поиска (Bing RSS по site:t.me), каталогов, которые вы укажете, и ваших списков. "
        "Каждый кандидат сначала проверяется на доступность и релевантность; автоматически ничего не добавляется."
    )
    discovery_cfg = SourceConfigStore(settings).telegram_discovery()
    with st.expander("⚙️ Запросы веб-поиска и URL каталогов", expanded=False):
        with st.form("lh_tg_discovery_cfg"):
            queries_text = st.text_area("Поисковые запросы (по одному в строке)", value="\n".join(discovery_cfg["web_queries"]), height=130, key="tg_disc_queries")
            catalogs_text = st.text_area("URL публичных каталогов Telegram-каналов (по одному в строке; пусто = не использовать)", value="\n".join(discovery_cfg["catalog_urls"]), height=90, key="tg_disc_catalogs")
            save_cfg = st.form_submit_button("💾 Сохранить запросы и каталоги")
        if save_cfg:
            try:
                SourceConfigStore(settings).set_telegram_discovery(web_queries=queries_text.splitlines(), catalog_urls=catalogs_text.splitlines())
                log_event(repo, "settings", "Сохранены запросы и каталоги для поиска Telegram-источников.")
                set_flash("success", "Сохранено. Применяется при следующем сборе кандидатов.")
            except Exception as exc:
                set_flash("error", str(exc))
            st.rerun()

    with st.form("lh_tg_disc_manual"):
        manual = st.text_area("Свои кандидаты: ссылки или @username (по одному в строке)", height=90, key="tg_disc_manual", placeholder="https://t.me/channel_name\n@some_channel")
        add_manual = st.form_submit_button("➕ Добавить в список кандидатов")
    if add_manual:
        fresh = candidates_from_text(manual, origin="manual", detail="Введено вручную")
        existing = [Candidate(**c) for c in (st.session_state.get("lh_tg_candidates") or [])]
        merged = merge_candidates(existing, fresh)
        st.session_state["lh_tg_candidates"] = [c.__dict__ for c in merged]
        set_flash("success" if fresh else "info", f"Добавлено кандидатов: {len(fresh)}." if fresh else "Кандидаты не распознаны.")
        st.rerun()

    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("🔎 Собрать кандидатов (упоминания + веб + каталоги)", key="tg_disc_collect", width="stretch"):
            cands: list[Candidate] = []
            errors: list[str] = []
            with st.spinner("Собираю кандидатов из сохранённых сообщений, веб-поиска и каталогов…"):
                cands.extend(candidates_from_saved_messages(repo))
                web_cands, web_errors = candidates_from_web(settings)
                cands.extend(web_cands)
                errors.extend(web_errors)
                catalogs = default_catalog_urls(settings)
                if catalogs:
                    cat_cands, cat_errors = candidates_from_catalogs(settings, catalogs)
                    cands.extend(cat_cands)
                    errors.extend(cat_errors)
            existing = [Candidate(**c) for c in (st.session_state.get("lh_tg_candidates") or [])]
            merged = merge_candidates(existing, cands)
            st.session_state["lh_tg_candidates"] = [c.__dict__ for c in merged]
            st.session_state["lh_tg_discovery_errors"] = errors
            set_flash(
                "success" if merged else "warning",
                f"Кандидатов всего: {len(merged)} (найдено сейчас: {len(cands)})." + (f" Ошибок/предупреждений: {len(errors)}." if errors else ""),
            )
            log_event(repo, "telegram", f"Сбор кандидатов Telegram-источников: всего {len(merged)}, ошибок {len(errors)}.", level="info" if not errors else "warning")
            st.rerun()
    with c2:
        if st.button("💬 Мои диалоги Telegram", key="tg_disc_dialogs", width="stretch", help="Читает только те диалоги, которые уже доступны подключённому аккаунту через официальный API. Ничего не отправляет и не вступает в чаты."):
            errors = []
            cands = []
            with st.spinner("Читаю доступные диалоги через официальный Telegram API…"):
                try:
                    cands = service.dialog_candidates()
                except Exception as exc:
                    errors = [f"Мои диалоги: {exc}"]
            existing = [Candidate(**c) for c in (st.session_state.get("lh_tg_candidates") or [])]
            merged = merge_candidates(existing, cands)
            st.session_state["lh_tg_candidates"] = [c.__dict__ for c in merged]
            st.session_state["lh_tg_discovery_errors"] = errors
            if errors:
                set_flash("warning", errors[0])
            else:
                set_flash("success" if cands else "info", f"Кандидатов из моих диалогов: {len(cands)}. Всего в списке: {len(merged)}.")
            log_event(repo, "telegram", f"Кандидаты из диалогов Telegram: найдено {len(cands)}, всего {len(merged)}, ошибок {len(errors)}.", level="info" if not errors else "warning")
            st.rerun()
    with c3:
        if st.button("🧹 Очистить список кандидатов", key="tg_disc_clear", width="stretch"):
            for key in ("lh_tg_candidates", "lh_tg_discovery_errors", "lh_tg_cand_checks"):
                st.session_state.pop(key, None)
            st.rerun()
    errors = st.session_state.get("lh_tg_discovery_errors") or []
    if errors:
        with st.expander(f"⚠️ Ошибки/предупреждения сбора ({len(errors)})", expanded=False):
            for item in errors[:20]:
                st.text(item)
    raw_candidates = st.session_state.get("lh_tg_candidates") or []
    if not raw_candidates:
        st.caption("Кандидатов пока нет. Нажмите «Собрать кандидатов» или добавьте ссылки вручную — затем проверьте доступность и релевантность.")
        return
    checks = st.session_state.get("lh_tg_cand_checks") or {}
    origin_labels = {"mentions": "упоминания в сообщениях", "web": "веб-поиск", "catalog": "каталог", "manual": "вручную", "dialogs": "мои диалоги"}
    st.caption(f"Кандидатов: {len(raw_candidates)} · показаны первые 40. «Проверить» выполняет реальный запрос через официальный API; «Добавить» доступно только для доступных бесед.")
    for idx, item in enumerate(raw_candidates[:40]):
        cand = Candidate(**item) if isinstance(item, dict) else item
        check = checks.get(cand.value)
        with st.container(border=True):
            h1, h2, h3, h4 = st.columns([2.6, 1.8, 1, 1])
            with h1:
                st.markdown(f"**{cand.value}**")
                st.caption(f"{origin_labels.get(cand.origin, cand.origin)} · упоминаний: {cand.mentions}" + (f" · {cand.detail}" if cand.detail else ""))
            with h2:
                if check:
                    if check.get("accessible"):
                        rel = check.get("relevance_score")
                        rel_text = f" · релевантность {rel * 100:.0f}%" if rel is not None else ""
                        title = (check.get("info") or {}).get("title")
                        st.caption(f"🟢 доступен{(' · «' + title + '»') if title else ''}{rel_text}")
                    else:
                        st.caption(f"🔴/🔒 {truncate(check.get('error') or 'недоступен', 110)}")
                else:
                    st.caption("не проверен")
            key_suffix = f"{idx}_{abs(hash(cand.value)) % 100000}"
            with h3:
                if st.button("Проверить", key=f"tg_cand_check_{key_suffix}", width="stretch"):
                    with st.spinner(f"Проверяю {cand.value}…"):
                        checks[cand.value] = service.check_link(cand.value, limit=3)
                    st.session_state["lh_tg_cand_checks"] = checks
                    st.rerun()
            with h4:
                can_add = bool((check or {}).get("can_add"))
                if st.button("Добавить", disabled=not can_add, key=f"tg_cand_add_{key_suffix}", width="stretch"):
                    try:
                        added = service.add_resolved_source((check or {})["info"])
                        log_event(repo, "settings", f"Добавлен Telegram-источник из кандидатов: {added.display_name}.")
                        set_flash("success", f"Добавлено: {added.display_name}.")
                    except Exception as exc:
                        set_flash("error", f"Не удалось добавить: {exc}")
                    st.rerun()
            if check and (check.get("error") or check.get("sample")):
                with st.expander("Результат проверки", expanded=False):
                    if check.get("error"):
                        st.warning(check["error"])
                    if check.get("quality"):
                        st.caption(quality_caption(check.get("quality")))
                    if not check.get("can_add"):
                        reason = _add_block_reason(check)
                        if reason:
                            st.caption(f"⛔ Добавить нельзя: {reason}")
                    info = check.get("info") or {}
                    if info.get("title"):
                        st.caption(f"{info.get('title')} · {info.get('kind')} · @{info.get('username') or '—'}")
                    for sample in (check.get("sample") or [])[:3]:
                        st.text(truncate((sample.get("text") or "").replace("\n", " "), 220))


def render_telegram_sources_page(settings: Settings, repo: Database) -> None:
    section_head(
        "telegram_sources",
        "Центр Telegram-мониторинга: подключение официального API, публичные каналы и группы, словарь поиска, частота проверки и период истории, "
        "поиск новых источников. Читаются только беседы, к которым у аккаунта есть доступ; Telegram не даёт универсального доступа ко всем чатам.",
    )
    service = TelegramService(repo)
    service.ensure_bootstrap()
    store = TelegramSourceStore(repo)
    store_stats = store.stats()
    keywords = list_keywords(repo)
    monitor = get_telegram_monitor()
    mon = monitor.status()
    connected = bool(st.session_state.get("lh_tg_live_status", {}).get("authorized"))
    cards = [
        ("Telegram-аккаунт", "подключён" if connected else ("не проверен" if service.telethon_ready() else "не настроен"), "вход по коду на вкладке «Подключение»"),
        ("Источников", f"{store_stats['enabled']} / {store_stats['total']}", f"доступно: {store_stats['ok']} · проблемных: {store_stats['failed']}"),
        ("Обработано сообщений", str(store_stats["processed"]), f"кандидатов найдено: {store_stats['matched']}"),
        ("Словарь", str(len(keywords)), f"включено: {sum(1 for k in keywords if k['enabled'])}"),
        ("Мониторинг", "работает" if mon["running"] else "остановлен", f"циклов: {mon['cycles']} · ошибок: {mon['failures']}"),
        ("Последний успех", format_dt(store_stats.get("last_success_at"), fallback="—"), "хотя бы одной проверки"),
    ]
    st.html(
        '<div class="stat-grid" style="grid-template-columns:repeat(6,minmax(0,1fr))">'
        + "".join(
            f'<div class="stat-card"><div class="stat-label">{esc(a)}</div><div class="stat-value" style="font-size:1.25rem">{esc(b)}</div><div class="stat-sub">{esc(c)}</div></div>'
            for a, b, c in cards
        )
        + "</div>"
    )
    subpages = [
        "📡 Источники и мониторинг", "🔐 Подключение Telegram", "🔎 Словарь поиска",
        "⚙️ Настройки поиска", "🧭 Найти новые источники",
    ]
    # segmented_control keeps the selected sub-page across st.rerun() (unlike st.tabs).
    subpage = st.segmented_control(
        "Подраздел «Telegram-источники»", subpages, default=subpages[0], selection_mode="single",
        required=True, key="lh_tg_subpage", label_visibility="collapsed", wrap=True,
    ) or subpages[0]
    if subpage == subpages[0]:
        _render_tg_sources_tab(service, store, repo, settings, monitor)
    elif subpage == subpages[1]:
        _render_tg_connection_tab(service, repo, settings)
    elif subpage == subpages[2]:
        _render_tg_keywords_tab(repo)
    elif subpage == subpages[3]:
        _render_tg_search_settings_tab(repo, settings)
    else:
        _render_tg_discovery_tab(service, store, repo, settings)


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

@st.fragment(run_every=1.5)
def job_status_fragment(settings: Settings) -> None:
    manager = get_job_manager()
    status = manager.status()
    running = bool(status.get("running"))
    prev = bool(st.session_state.get("lh_job_was_running", False))
    st.session_state["lh_job_was_running"] = running
    if prev and not running:
        # Job finished between fragment ticks -> refresh the whole page.
        st.rerun(scope="app")
    if running:
        st.info(f"⏳ Поиск выполняется в фоне: {status.get('message') or 'собираем публикации…'}")
    elif status.get("status") == "finished":
        st.success(f"✅ Поиск завершён: {truncate((status.get('message') or '').replace(chr(10), ' · '), 420)}")
    elif status.get("status") == "cancelled":
        st.warning(f"⏹ Поиск остановлен. {truncate((status.get('message') or '').replace(chr(10), ' · '), 420)}")
    elif status.get("status") == "error":
        st.error(f"❌ {status.get('message') or 'Ошибка фонового поиска'}")
    elif status.get("status") == "interrupted":
        st.warning(status.get("message") or "Поиск был прерван перезапуском приложения.")
    report = status.get("report")
    if report and not running:
        with st.expander("📋 Подробности последнего поиска", expanded=False):
            cols = st.columns(5)
            cols[0].metric("Новых", int(report.get("new_posts") or 0))
            cols[1].metric("Обновлено", int(report.get("updated_posts") or 0))
            cols[2].metric("Заказов", int(report.get("commercial_leads") or 0))
            cols[3].metric("Ответов", int(report.get("drafts_created") or 0))
            cols[4].metric("Ошибок", int(report.get("errors") or 0))
            rows = []
            for item in report.get("source_results", []):
                icon, label = STATUS_LABELS.get(item.get("status", ""), ("⚪", item.get("status", "—")))
                rows.append({
                    "Источник": item.get("label") or item.get("source"), "Статус": f"{icon} {label}",
                    "Получено": item.get("fetched", 0), "Новых": item.get("new_posts", 0),
                    "Обновлено": item.get("updated_posts", 0), "Заказов": item.get("new_leads", 0),
                    "Дублей": item.get("duplicates", 0), "Ошибок": item.get("errors", 0),
                    "Сообщение": truncate(item.get("message") or "", 160),
                })
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def render_dashboard(settings: Settings, repo: Database, learner: FeedbackLearner, counts: dict[str, int], stats: dict[str, Any]) -> None:
    section_head("dashboard", "Сводка по реальным данным, управление фоновым поиском и лучшие возможности. Запуск поиска не блокирует интерфейс; остановка сохраняет уже найденное.")
    manager = get_job_manager()
    status = manager.status()
    running = bool(status.get("running"))

    with st.container(border=True):
        panel_title("🚀 Поиск новых заказов")
        b1, b2, b3, b4 = st.columns([1.1, 1.1, 1, 1.6])
        with b1:
            if st.button("🚀 Начать поиск", type="primary", disabled=running, width="stretch", key="lh_dash_start"):
                start_search(repo, settings)
        with b2:
            if st.button("⏹ Остановить поиск", disabled=not running, width="stretch", key="lh_dash_stop"):
                stop_search(repo, settings)
        with b3:
            if st.button("🔄 Обновить результаты", width="stretch", key="lh_dash_refresh"):
                st.rerun()
        with b4:
            active_cfg = [k for k in ADAPTER_ORDER if build_all_adapters(settings)[k].is_enabled()]
            notify_ready = bool(settings.notify_configured and get_notify_config(repo, settings)["enabled"])
            st.caption(f"Включено источников: {len(active_cfg)} · уведомления: {'настроены' if notify_ready else 'не настроены'} · Qwen: {'вкл.' if settings.llm_enabled else 'выкл.'}")
        job_status_fragment(settings)

    panel_title("🧭 Разделы: главная панель")
    adapters = build_all_adapters(settings)
    main_keys = [k for k in ADAPTER_ORDER if is_main_source(k)]
    enabled_main = sum(1 for k in main_keys if adapters[k].is_enabled())
    tiles = [
        ("best_direct", "🎯", "Лучшие прямые заказы", counts.get("best_direct", 0)),
        ("today", "🆕", "Новые заказы сегодня", counts.get("today", 0)),
        ("budget", "💰", "Заказы с бюджетом", counts.get("budget", 0)),
        ("telegram", "✈️", "Telegram-заказы", counts.get("telegram", 0)),
        ("ru", "📘", "Русскоязычные", counts.get("ru", 0)),
        ("en", "📗", "Англоязычные", counts.get("en", 0)),
        ("budget_rub", "₽", "Заказы в рублях", counts.get("budget_rub", 0)),
        ("budget_usd", "$", "В долларах", counts.get("budget_usd", 0)),
        ("no_budget", "💸", "Без указанного бюджета", counts.get("no_budget", 0)),
        ("favorites", "❤️", "Избранное", counts.get("favorites", 0)),
        ("history", "🕘", "История", repo.count_events()),
        ("no_contact", "🚫", "Нет прямого контакта", counts.get("no_contact", 0)),
        ("old", "📦", "Старые публикации", counts.get("old", 0)),
        ("sources_diag", "🩺", "Диагностика источников", f"{enabled_main}/{len(main_keys)}"),
    ]
    for row in (tiles[:7], tiles[7:]):
        cols = st.columns(7)
        for col, (key, icon, label, value) in zip(cols, row):
            with col:
                with st.container(border=True):
                    st.caption(f"{icon} {label}")
                    st.markdown(f"### {value}")
                    if st.button("Открыть", key=f"lh_dash_go_{key}", width="stretch"):
                        st.session_state["lh_nav_view"] = key
                        st.rerun()

    cards = [
        ("Новых заказов", str(counts.get("new", 0)), f"порог показа ≥ {settings.min_score_to_show:.0f}"),
        ("Сильных ≥75", str(stats.get("strong_leads", 0)), f"из них 90+: {stats.get('very_strong_leads', 0)}"),
        ("Лучших в очереди", str(counts.get("best", 0)), "оценка ≥ 75, без архива"),
        ("AI-ответов", str(counts.get("replies", 0)), f"отредактировано вручную: {stats.get('edited_replies', 0)}"),
        ("Заказов с бюджетом", str(counts.get("budget", 0)), "только ₽ или $, без пересчёта"),
        ("Скрыто / архив", f"{stats.get('hidden_leads', 0)} / {stats.get('archived', 0)}", f"всего публикаций: {stats.get('total_posts', 0)}"),
    ]
    st.html(
        '<div class="stat-grid">'
        + "".join(
            f'<div class="stat-card"><div class="stat-label">{esc(label)}</div><div class="stat-value">{esc(value)}</div><div class="stat-sub">{esc(sub)}</div></div>'
            for label, value, sub in cards
        )
        + "</div>"
    )

    panel_title("⚡ Быстрые фильтры")
    with st.container(border=True):
        c1, c2, c3, c4, c5, c6 = st.columns([1.25, 1.35, 1.05, 1.25, 1.05, 1.25])
        with c1:
            dash_langs = st.multiselect("Язык", list(LANGUAGE_FILTER_OPTIONS.keys()), default=list(LANGUAGE_FILTER_OPTIONS.keys()), key="dash_lang")
        with c2:
            dash_budget = st.selectbox("Бюджет", ["Любой", "Есть бюджет (₽ или $)", "Только рубли", "Только доллары", "Без указанного бюджета"], key="dash_budget")
        with c3:
            dash_period = st.selectbox("Свежесть", ["За 24 часа", "За 3 дня", "За 7 дней", "За 14 дней", "За 30 дней"], index=2, key="dash_period")
        with c4:
            source_choices = ["Все основные источники"] + [adapters[k].label for k in main_keys]
            dash_source = st.selectbox("Источник", source_choices, key="dash_source")
        with c5:
            dash_min = st.slider("Рейтинг от", 0, 100, 60, step=5, key="dash_score")
        with c6:
            dash_query = st.text_input("Поиск", placeholder="слова или \"фраза\"", key="dash_query")
    budget_choice_map = {"Любой": "any", "Есть бюджет (₽ или $)": "stated", "Только рубли": "rub", "Только доллары": "usd", "Без указанного бюджета": "not_stated"}
    period_choice_map = {"За 24 часа": 1, "За 3 дня": 3, "За 7 дней": 7, "За 14 дней": 14, "За 30 дней": 30}
    source_label_map = {adapters[k].label: k for k in main_keys}
    quick_filters = LeadFilters(
        query=dash_query,
        sources=[source_label_map[dash_source]] if dash_source in source_label_map else [],
        languages=[LANGUAGE_FILTER_OPTIONS[x] for x in dash_langs if x in LANGUAGE_FILTER_OPTIONS],
        budget=budget_choice_map.get(dash_budget, "any"),
        min_score=float(dash_min) if dash_min > 0 else None,
        sort="score",
        only_ru_en=True,
        include_unsupported_currency=False,
        contact_group="direct",
        include_limited_sources=False,
        fresh_days=period_choice_map.get(dash_period, 7),
        include_noncommercial=False,
        include_hidden=False,
        include_archived=False,
        limit=60,
    )
    quick_cards = repo.search_leads(quick_filters)
    if quick_cards:
        render_cards(quick_cards, settings, repo, learner, "dash_quick", "lh_page_dash_quick", "dash_quick")
    else:
        st.caption("По быстрым фильтрам ничего не найдено. Ослабьте рейтинг/свежесть или запустите поиск. В выборку попадают только RU/EN-заказы с прямым контактом автора в RUB/USD или без бюджета.")

    panel_title("⭐ Лучшие прямые заказы сейчас")
    top = repo.query_view("best_direct", min_show=settings.min_score_to_show, best_min=BEST_MIN_SCORE, sort="score", limit=3)
    if top:
        for card in top:
            if card.source == "telegram":
                render_telegram_card(card, settings, repo, learner, "dashboard")
            else:
                render_lead_card(card, settings, repo, learner, "dashboard")
    else:
        empty_state("🎯", "Пока нет прямых заказов с оценкой ≥ 75", "Нажмите «🚀 Начать поиск». В этот блок попадают только свежие RU/EN-заказы (7 дней) с прямым контактом автора и бюджетом в ₽/$ или без суммы. Остальные публикации — в разделах «Нет прямого контакта» и «Старые публикации».")

    c1, c2 = st.columns([1.2, 1])
    with c1:
        panel_title("🕘 Последние события")
        events = repo.list_events(6)
        if events:
            df = pd.DataFrame([
                {"Время": parse_local_date(e["created_at"]), "Тип": e["kind"], "Уровень": e["level"], "Событие": truncate(e["message"], 150)}
                for e in events
            ])
            st.dataframe(df, hide_index=True, width="stretch")
        else:
            st.caption("Событий пока нет. Здесь появятся запуски поиска, изменения статусов, отзывы и настройки.")
    with c2:
        panel_title("📡 Состояние источников")
        states = {row["source"]: row for row in repo.source_states()}
        rows = []
        for key in ADAPTER_ORDER:
            adapter = build_all_adapters(settings)[key]
            info = source_info(key)
            row = states.get(key)
            if not is_main_source(key):
                status_text = f"⛔ исключён ({info['category_label']})"
            elif not adapter.is_enabled():
                status_text = "⚫ выключен"
            elif row:
                icon, label = STATUS_LABELS.get(row.get("last_status") or "", ("⚪", row.get("last_status") or "—"))
                status_text = f"{icon} {label}"
            else:
                status_text = "⚪ не запускался"
            rows.append({
                "Источник": adapter.label, "Категория": info["category_label"], "Статус": status_text,
                "Новых": (row or {}).get("last_new_posts", 0) if is_main_source(key) else 0,
                "Заказов": (row or {}).get("last_new_leads", 0) if is_main_source(key) else 0,
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=320)
        st.caption("Площадки с рейтингами, отзывами, платными откликами и конкурсами не подключены к основному поиску: в нём только прямые заказы RU/EN с бюджетом RUB/USD или без бюджета.")


def render_sources_diagnostics(settings: Settings, repo: Database) -> None:
    section_head(
        "sources_diag",
        "Диагностика источников по реальным данным: статус, дата последней проверки и последнего успеха, получено публикаций, "
        "подходящих лидов и лидов с прямым контактом. Кнопка «Проверить сейчас» выполняет реальный запрос к источнику и сохраняет статистику.",
    )
    adapters = build_all_adapters(settings)
    store = SourceConfigStore(settings)
    stats_by_source = repo.source_stats()

    for key in ADAPTER_ORDER:
        adapter = adapters[key]
        info = source_info(key)
        data = stats_by_source.get(key) or {}
        enabled = store.adapter_enabled(key)
        main = is_main_source(key)
        with st.container(border=True):
            c1, c2, c3 = st.columns([2.6, 1.45, 1.05])
            with c1:
                st.markdown(f"**{source_icon(key)} {adapter.label}** · `{key}`")
                st.caption(f"{info['icon']} {info['category_label']} · {info['contact']}")
                if not main:
                    st.warning(f"⛔ Исключён из основного поиска: {info['notes']}")
                elif not enabled:
                    st.caption("⚪ Выключен в настройках источника — в основном поиске не участвует.")
                else:
                    st.caption("🟢 Включён в основном поиске.")
            with c2:
                icon, label = STATUS_LABELS.get(data.get("last_status") or "", ("⚪", data.get("last_status") or "не проверялся"))
                if not main:
                    status_text = f"⛔ исключён ({info['category_label']})" + (f" · запуск: {icon} {label}" if data.get("last_run_at") else "")
                elif not enabled:
                    status_text = "⚫ выключен" + (f" · прошлый запуск: {icon} {label}" if data.get("last_run_at") else "")
                elif data.get("last_run_at"):
                    status_text = f"{icon} {label}"
                else:
                    status_text = "⚪ не проверялся"
                st.markdown(f"**Статус:** {status_text}")
                st.caption(f"Последняя проверка: {format_dt(parse_iso(data.get('last_run_at')))}")
                st.caption(f"Последний успех: {format_dt(parse_iso(data.get('last_success_at')))}")
            with c3:
                check_clicked = st.button("🩺 Проверить сейчас", key=f"diag_check_{key}", width="stretch")
                if not enabled:
                    st.caption("Выключен — сетевой запрос не выполняется.")
                elif main:
                    st.caption("Реальный сбор через основной конвейер (без уведомлений).")
                else:
                    st.caption("Реальный запрос fetch_safe(limit=2); в основной поиск не добавляется.")
            if check_clicked:
                if not enabled:
                    set_flash("info", f"{adapter.label}: источник выключен — сетевой запрос не выполнялся. Включите его в «Настройках источников».")
                elif main:
                    with st.spinner(f"Проверяю {adapter.label} реальным запросом…"):
                        try:
                            report = CollectionPipeline(settings, repo, adapters=[adapter]).run(source_keys=[key], notify=False)
                            summary = report.source_results[0] if report.source_results else None
                            status = summary.status if summary else ("ok" if report.errors == 0 else "partial")
                            message = (summary.message if summary else "") or f"получено {report.fetched}, новых {report.new_posts}, лидов {report.new_leads}, ошибок {report.errors}"
                            level = "success" if status == "ok" else ("warning" if status == "partial" else "error")
                            set_flash(level, f"{adapter.label}: {status} — {truncate(message, 420)}")
                            log_event(repo, "source_check", f"Диагностика {adapter.label}: {status} — {truncate(message, 300)}", level="info" if status == "ok" else ("warning" if status == "partial" else "error"))
                        except Exception as exc:
                            set_flash("error", f"{adapter.label}: ошибка проверки — {truncate(str(exc), 300)}")
                            log_event(repo, "source_check", f"Диагностика {adapter.label}: ошибка — {truncate(str(exc), 300)}", level="error")
                else:
                    started = utcnow()
                    with st.spinner(f"Проверяю {adapter.label} реальным запросом (limit=2)…"):
                        try:
                            result = adapter.fetch_safe(limit=2)
                        except Exception as exc:
                            result = None
                            error_text = str(exc)
                    finished = utcnow()
                    duration_ms = int((finished - started).total_seconds() * 1000)
                    if result is None:
                        set_flash("error", f"{adapter.label}: ошибка проверки — {truncate(error_text, 300)}")
                        log_event(repo, "source_check", f"Диагностика {adapter.label}: ошибка — {truncate(error_text, 300)}", level="error")
                    else:
                        fetched = len(result.posts)
                        message = (result.error or "") or (f"получено публикаций: {fetched}" if result.status == "ok" else f"статус: {result.status}")
                        try:
                            repo.record_source_run(
                                source=key, started_at=started, finished_at=finished, status=result.status,
                                fetched=fetched, new_posts=0, new_leads=0, duplicates=0,
                                errors=0 if result.status in {"ok", "partial"} else 1,
                                message=message, duration_ms=duration_ms,
                            )
                        except Exception as exc:
                            log_event(repo, "source_check", f"Не удалось сохранить статистику {adapter.label}: {truncate(str(exc), 200)}", level="warning")
                        level = "success" if result.status == "ok" else ("warning" if result.status == "partial" else "error")
                        set_flash(level, f"{adapter.label}: {result.status} · публикаций: {fetched}. {truncate(result.error or '', 280)}")
                        log_event(repo, "source_check", f"Диагностика {adapter.label}: {result.status}, публикаций {fetched}. {truncate(result.error or '', 240)}", level="info" if result.status == "ok" else ("warning" if result.status == "partial" else "error"))
                st.rerun()

            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Получено публикаций", data.get("posts", 0))
            m2.metric("Подходящих лидов", data.get("suitable", 0))
            m3.metric("Заказов", data.get("orders", 0))
            m4.metric("С прямым контактом", data.get("orders_direct", 0))
            m5.metric("Последний запуск: получено", data.get("last_fetched", 0))
            m6.metric("Скрыто", data.get("hidden", 0))
            if data.get("last_fetched_at"):
                st.caption(f"Последнее получение публикаций: {format_dt(parse_iso(data.get('last_fetched_at')))}")
            if data.get("last_error") or data.get("last_message"):
                st.caption("⚠️ " + truncate(str(data.get("last_error") or data.get("last_message")), 420))

    st.caption(
        "Фриланс-биржи и площадки с отзывами, рейтингами, портфолио, платными откликами, конкурсами или внутренним отбором "
        "не подключены к поиску и не отображаются в результатах. Допустимые бюджеты: только RUB, USD или без бюджета; "
        "языки: только русский и английский."
    )
    st.caption("Категории источников: " + " · ".join(f"{CATEGORY_ICONS[k]} {v}" for k, v in CATEGORY_LABELS.items() if k in MAIN_CATEGORIES) + ". В основном поиске участвуют только «Прямой контакт без рейтинга» и «Прямой контакт с дополнительной регистрацией».")


# ---------------------------------------------------------------------------
# History + errors
# ---------------------------------------------------------------------------

def render_history(repo: Database) -> None:
    section_head("history", "История запусков, событий и уведомлений. Очистка истории не удаляет лиды, ответы, отзывы и настройки.")
    events = repo.list_events(150)
    if events:
        df = pd.DataFrame([
            {
                "Время": parse_local_date(e["created_at"]), "Тип": e["kind"], "Уровень": e["level"],
                "Лид": e.get("lead_title") or (f"#{e['lead_id']}" if e.get("lead_id") else ""),
                "Событие": e["message"],
            }
            for e in events
        ])
        st.dataframe(df, hide_index=True, width="stretch", height=420)
    else:
        empty_state("🕘", "История пуста", "Запустите поиск или выполните действия с лидами — события появятся здесь.")

    with st.expander("🧾 История запусков источников (последние 40)", expanded=False):
        runs = repo.recent_runs(40)
        if runs:
            df_runs = pd.DataFrame(runs)[["finished_at", "source", "status", "fetched", "new_posts", "new_leads", "duplicates", "errors", "duration_ms", "message"]]
            df_runs["finished_at"] = df_runs["finished_at"].map(parse_local_date)
            df_runs = df_runs.rename(columns={"finished_at": "Завершён", "source": "Источник", "status": "Статус", "fetched": "Получено", "new_posts": "Новых", "new_leads": "Заказов", "duplicates": "Дублей", "errors": "Ошибок", "duration_ms": "мс", "message": "Сообщение"})
            st.dataframe(df_runs, hide_index=True, width="stretch")
        else:
            st.caption("Запусков ещё не было.")

    with st.expander("📨 Уведомления (последние 30)", expanded=False):
        notifs = repo.recent_notifications(30)
        if notifs:
            df_n = pd.DataFrame(notifs)[["sent_at", "lead_id", "status", "error"]]
            df_n["sent_at"] = df_n["sent_at"].map(parse_local_date)
            df_n = df_n.rename(columns={"sent_at": "Время", "lead_id": "Лид", "status": "Статус", "error": "Ошибка"})
            st.dataframe(df_n, hide_index=True, width="stretch")
        else:
            st.caption("Уведомления ещё не отправлялись.")

    st.markdown("---")
    confirm = st.checkbox("Подтверждаю очистку истории событий, запусков и уведомлений", key="lh_history_confirm")
    if st.button("🧹 Очистить историю", disabled=not confirm, key="lh_history_clear", width="content"):
        result = repo.clear_history()
        log_event(repo, "maintenance", f"История очищена: события={result['events']}, запуски={result['source_runs']}, уведомления={result['notifications']}.")
        set_flash("success", f"История очищена. Лиды и настройки сохранены. Удалено: события {result['events']}, запуски {result['source_runs']}, уведомления {result['notifications']}.")
        st.rerun()


def render_errors(settings: Settings, repo: Database) -> None:
    section_head("errors", "Журнал ошибок и предупреждений: сбои источников, ошибки анализа, LLM-fallback, уведомления. Секреты и API-ключи в журнал не записываются.")
    errors = repo.list_events(250, errors_only=True)
    if errors:
        df = pd.DataFrame([
            {
                "Время": parse_local_date(e["created_at"]), "Уровень": "❌ ошибка" if e["level"] == "error" else "⚠️ предупреждение",
                "Тип": e["kind"], "Источник": (e.get("meta") or {}).get("source", ""), "Сообщение": e["message"],
            }
            for e in errors
        ])
        st.dataframe(df, hide_index=True, width="stretch", height=420)
    else:
        empty_state("✅", "Ошибок и предупреждений нет", "Когда источник станет недоступен, Qwen вернёт ошибку или упадёт обработка публикации — запись появится здесь с понятной причиной.")

    with st.expander("🧾 Неудачные и частичные запуски источников", expanded=False):
        runs = [r for r in repo.recent_runs(100) if r["status"] in {"unavailable", "error", "partial"} or r["errors"] > 0]
        if runs:
            df = pd.DataFrame(runs)[["finished_at", "source", "status", "errors", "message"]]
            df["finished_at"] = df["finished_at"].map(parse_local_date)
            df = df.rename(columns={"finished_at": "Время", "source": "Источник", "status": "Статус", "errors": "Ошибок", "message": "Сообщение"})
            st.dataframe(df, hide_index=True, width="stretch")
        else:
            st.caption("Неудачных запусков нет.")

    with st.expander("📄 Файл лога приложения (последние 40 строк)", expanded=False):
        log_path = settings.resolved_data_dir / "bidloom.log"
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
            st.text("\n".join(lines) if lines else "Лог пока пуст.")
        except OSError:
            st.caption("Файл лога ещё не создан.")

    st.markdown("---")
    confirm = st.checkbox("Подтверждаю очистку журнала ошибок и предупреждений", key="lh_errors_confirm")
    if st.button("🧹 Очистить журнал ошибок", disabled=not confirm, key="lh_errors_clear"):
        removed = repo.clear_error_log()
        log_event(repo, "maintenance", f"Журнал ошибок очищен (удалено записей: {removed}).")
        set_flash("success", f"Журнал ошибок очищен (удалено записей: {removed}).")
        st.rerun()


# ---------------------------------------------------------------------------
# AI replies page shortcut + export helpers
# ---------------------------------------------------------------------------

def _source_options(settings: Settings) -> list[tuple[str, str]]:
    adapters = build_all_adapters(settings)
    return [(k, adapters[k].label) for k in ADAPTER_ORDER]


def build_csv_from_cards(cards: list[LeadCard]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow([
        "id", "score", "tier", "lead_type", "is_commercial", "source", "service", "title", "task_summary",
        "url", "published_at", "discovered_at", "language", "country", "budget_stated", "budget_min",
        "budget_max", "budget_currency", "budget_rub_estimate", "urgency", "contact_status", "contact_primary",
        "author", "status", "is_favorite", "reply_style", "reply_generator",
    ])
    for c in cards:
        writer.writerow([
            c.id, c.score, SCORE_TIER_LABELS.get(c.score_tier, c.score_tier), c.lead_type, int(c.is_commercial),
            c.source, c.recommended_service or c.service_label, c.title, c.task_summary, c.url,
            c.published_at.isoformat() if c.published_at else "", c.discovered_at.isoformat() if c.discovered_at else "",
            c.language, c.country or "", int(c.budget_stated), c.budget_min, c.budget_max, c.budget_currency,
            c.budget_rub_estimate, c.urgency, c.contact_status, c.contact.primary_method,
            c.author_name or c.author_username or "", c.status, int(c.is_favorite),
            c.reply.style if c.reply else "", c.reply.generator if c.reply else "",
        ])
    return ("\ufeff" + buffer.getvalue()).encode("utf-8")


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def render_stats(settings: Settings, repo: Database, learner: FeedbackLearner, stats: dict[str, Any]) -> None:
    section_head("stats", "Статистика строится только по реально полученным данным. Оценки не завышаются: 90+ — очень перспективный, 75–89 — перспективный, 50–74 — требует проверки, <50 — низкий приоритет.")
    cards = [
        ("Публикаций получено", str(stats["total_posts"]), f"проанализировано {stats['analyzed_posts']} · ошибок {stats['error_posts']}"),
        ("Коммерческих заказов", str(stats["commercial_leads"]), f"выполнимых: {stats['relevant_leads']}"),
        ("Новых заказов", str(stats["new_orders"]), f"порог показа ≥ {settings.min_score_to_show:.0f}"),
        ("Сильных заказов", str(stats["strong_leads"]), f"из них 90+: {stats.get('very_strong_leads', 0)}"),
        ("AI-ответов", str(stats["replies"]), f"отредактировано вручную: {stats['edited_replies']}"),
        ("Оценено вами", str(stats["evaluated_leads"]), f"средний балл заказов: {stats['avg_commercial_score']}"),
    ]
    st.html(
        '<div class="stat-grid">'
        + "".join(
            f'<div class="stat-card"><div class="stat-label">{esc(label)}</div><div class="stat-value">{esc(value)}</div><div class="stat-sub">{esc(sub)}</div></div>'
            for label, value, sub in cards
        )
        + "</div>"
    )
    st.caption(
        f"Скрыто лидов: {stats.get('hidden_leads', 0)} · в архиве: {stats['archived']} · обработано: {stats['processed']} · "
        f"избранных: {stats['favorites']} · проанализировано Qwen: {stats['llm_analyzed']} · ошибок обработки: {stats['error_posts']}."
    )

    panel_title("Активность за 14 дней")
    df_day = pd.DataFrame(stats["by_day"]).rename(columns={"day": "Дата", "posts": "Публикаций", "commercial": "Коммерческих заказов"})
    st.line_chart(df_day.set_index("Дата"), height=240)

    col_left, col_right = st.columns([1.15, 1])
    with col_left:
        panel_title("Источники")
        if stats["by_source"]:
            df_src = pd.DataFrame(stats["by_source"]).rename(columns={"label": "Источник", "posts": "Публикаций", "commercial": "Заказов", "avg_score": "Средний балл", "max_score": "Макс. балл", "drafts": "Ответов"})[["Источник", "Публикаций", "Заказов", "Средний балл", "Макс. балл", "Ответов"]]
            st.dataframe(df_src, hide_index=True, width="stretch", height=260)
        else:
            st.info("Пока нет данных по источникам.")
    with col_right:
        panel_title("Типы публикаций")
        if stats.get("by_type"):
            df_type = pd.DataFrame(stats["by_type"])
            df_type["Тип"] = df_type["type"].map(lambda x: LEAD_TYPE_LABELS.get(x, x))
            df_type = df_type.rename(columns={"count": "Количество"})[["Тип", "Количество"]]
            st.bar_chart(df_type.set_index("Тип")[["Количество"]], height=260)
        else:
            st.info("Пока нет публикаций.")

    col_svc, col_hist = st.columns([1, 1])
    with col_svc:
        panel_title("Структура заказов по услугам")
        if stats["by_service"]:
            df_svc = pd.DataFrame(stats["by_service"]).rename(columns={"label": "Услуга", "count": "Заказов"})
            st.bar_chart(df_svc.set_index("Услуга")[["Заказов"]], height=240)
        else:
            st.info("Коммерческих заказов пока нет.")
    with col_hist:
        panel_title("Распределение оценок")
        df_hist = pd.DataFrame({"Баллы": list(stats["score_histogram"].keys()), "Заказов": list(stats["score_histogram"].values())})
        st.bar_chart(df_hist.set_index("Баллы")[["Заказов"]], height=240)

    panel_title("Способы связи по коммерческим заказам")
    if stats.get("by_contact_status"):
        df_contact = pd.DataFrame(stats["by_contact_status"])
        df_contact["Способ связи"] = df_contact["status"].map(lambda x: CONTACT_STATUS_LABELS.get(x, x))
        df_contact = df_contact.rename(columns={"count": "Заказов"})[["Способ связи", "Заказов"]]
        st.bar_chart(df_contact.set_index("Способ связи")[["Заказов"]], height=220)
    else:
        st.info("Нет коммерческих заказов для статистики связи.")

    col_funnel, col_info = st.columns([1.25, 1])
    with col_funnel:
        panel_title("Воронка по вашей обратной связи")
        f = stats["funnel"]
        funnel = [
            (f["evaluated"], "—", "оценено заказов"), (f["contacted"], f"{f['contact_rate']}%", "удалось связаться"),
            (f["replied"], f"{f['reply_rate']}%", "получен ответ"), (f["won"], f"{f['win_rate']}%", "получен заказ"),
            (f["paid"], f"{f['payment_rate']}%", "получена оплата"),
        ]
        st.html(
            '<div class="funnel-grid">'
            + "".join(f'<div class="funnel-card"><div class="n">{esc(n)}</div><div class="p">{esc(p)}</div><div class="l">{esc(l)}</div></div>' for n, p, l in funnel)
            + "</div>"
        )
        st.caption("Проценты считаются от числа лидов, по которым вы оставили любой отзыв. Это личная статистика, а не гарантия дохода.")
    with col_info:
        panel_title("Экспорт")
        all_commercial = repo.query_view("commercial", min_show=0, best_min=0)
        st.download_button(
            "⬇️ Скачать все коммерческие заказы (CSV)", data=build_csv_from_cards(all_commercial),
            file_name=f"bidloom_leads_{datetime.now().strftime('%Y%m%d_%H%M')}.csv", mime="text/csv",
            key="lh_download_all_stats", width="stretch",
        )
        st.caption("CSV содержит оценку, тип, бюджет, контакт, статус и выбранный стиль ответа. Скрытые лиды в экспорт не входят.")

    panel_title("🧠 Чему научилась система на ваших отзывах")
    learned = learner.describe()
    summary = learner.summary()
    st.caption(
        f"Локальное обучение: {'включено' if summary['enabled'] else 'выключено'} · активных признаков: {summary['learned_features']} · "
        f"минимум примеров: {summary['min_samples']} · предел корректировки: ±{summary['max_adjustment']:.0f} баллов. "
        "Корректировка применяется к новым публикациям и сразу пересчитывает текущие оценки."
    )
    if learned:
        df_learned = pd.DataFrame(learned)
        df_learned["Направление"] = df_learned["direction"].map({"up": "⬆ повышает", "down": "⬇ понижает", "neutral": "• нейтрально"})
        df_learned = df_learned.rename(columns={"label": "Признак", "samples": "Примеров", "good": "Положительных", "bad": "Отрицательных", "good_share": "Доля хороших", "contribution": "Вклад в балл"})
        st.dataframe(df_learned[["Признак", "Примеров", "Положительных", "Отрицательных", "Доля хороших", "Вклад в балл", "Направление"]].head(24), hide_index=True, width="stretch")
        if st.button("🧹 Очистить статистику обучения", key="lh_clear_learning"):
            changed = learner.clear()
            log_event(repo, "feedback", f"Статистика обучения очищена; оценки пересчитаны (записей: {changed}).")
            set_flash("info", f"Статистика обучения очищена; оценки пересчитаны по базовым правилам (записей: {changed}).")
            st.rerun()
    else:
        st.info("Отзывов пока нет. Оценивайте лиды в карточках — после 2 отзывов по признаку начнут действовать локальные поправки.")

    panel_title("Состояние источников")
    adapters = build_all_adapters(settings)
    states = {row["source"]: row for row in repo.source_states()}
    rows = []
    for key in ADAPTER_ORDER:
        adapter = adapters[key]
        row = states.get(key)
        if not adapter.is_enabled():
            status = "⚫ выключен"
            row = row or {}
        elif row:
            icon, label = STATUS_LABELS.get(row.get("last_status") or "", ("⚪", row.get("last_status") or "—"))
            status = f"{icon} {label}"
        else:
            status = "⚪ не запускался"
            row = {}
        rows.append({
            "Источник": adapter.label, "Тип": adapter.kind, "Статус": status, "Последний запуск": parse_local_date(row.get("last_run_at")),
            "Получено": row.get("last_fetched", 0), "Новых": row.get("last_new_posts", 0), "Заказов": row.get("last_new_leads", 0),
            "Дублей": row.get("last_duplicates", 0), "Сообщение": truncate(row.get("last_message", "") or "", 120),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Source settings
# ---------------------------------------------------------------------------

def _env_fields_form(repo: Database, settings: Settings) -> None:
    st.caption("Ключи и токены хранятся только в локальном `.env` (не в БД и не в логах). Пустое поле = оставить текущее значение. После сохранения перезапуск не требуется.")
    with st.form("lh_env_form"):
        c1, c2 = st.columns(2)
        with c1:
            llm_key = st.text_input("LLM_API_KEY (Qwen/OpenRouter)", type="password", placeholder="текущее значение не отображается", key="env_llm_key")
            gh_token = st.text_input("GITHUB_TOKEN", type="password", placeholder="текущее значение не отображается", key="env_gh_token")
            reddit_id = st.text_input("REDDIT_CLIENT_ID", type="password", placeholder="текущее значение не отображается", key="env_reddit_id")
            reddit_secret = st.text_input("REDDIT_CLIENT_SECRET", type="password", placeholder="текущее значение не отображается", key="env_reddit_secret")
        with c2:
            bot_token = st.text_input("TELEGRAM_NOTIFY_BOT_TOKEN", type="password", placeholder="текущее значение не отображается", key="env_bot_token")
            chat_id = st.text_input("TELEGRAM_NOTIFY_CHAT_ID", placeholder="например, 123456789", key="env_chat_id")
            tg_api_id = st.text_input("TELEGRAM_API_ID", placeholder="число с my.telegram.org", key="env_tg_api_id")
            tg_api_hash = st.text_input("TELEGRAM_API_HASH", type="password", placeholder="текущее значение не отображается", key="env_tg_hash")
            tg_phone = st.text_input("TELEGRAM_PHONE", placeholder="+7…", key="env_tg_phone")
        st.caption("Текущее состояние: " + " · ".join([
            f"LLM-ключ: {'задан' if settings.llm_api_key else 'не задан'}",
            f"GitHub token: {'задан' if settings.github_token else 'не задан'}",
            f"Reddit OAuth: {'настроен' if settings.reddit_oauth_configured else 'не настроен'}",
            f"Telegram user: {'credentials заданы' if settings.telegram_user_configured else 'не настроены'}",
            f"Telegram-бот: {'настроен' if settings.notify_configured else 'не настроен'}",
        ]))
        submitted = st.form_submit_button("💾 Сохранить секреты в .env", type="primary")
    if submitted:
        values = {
            "LLM_API_KEY": llm_key, "GITHUB_TOKEN": gh_token, "REDDIT_CLIENT_ID": reddit_id,
            "REDDIT_CLIENT_SECRET": reddit_secret, "TELEGRAM_NOTIFY_BOT_TOKEN": bot_token,
            "TELEGRAM_NOTIFY_CHAT_ID": chat_id, "TELEGRAM_API_ID": tg_api_id,
            "TELEGRAM_API_HASH": tg_api_hash, "TELEGRAM_PHONE": tg_phone,
        }
        saved = []
        try:
            for key, value in values.items():
                if (value or "").strip():
                    write_env_value(key, value.strip())
                    saved.append(key)
        except Exception as exc:
            log_event(repo, "settings", f"Ошибка сохранения .env: {type(exc).__name__}", level="error")
            set_flash("error", f"Не удалось сохранить .env: {type(exc).__name__}. Проверьте права на файл.")
            st.rerun()
        if saved:
            log_event(repo, "settings", f"Сохранены секреты в .env: {', '.join(saved)}.", meta={"keys": saved})
            set_flash("success", f"Сохранено в .env: {', '.join(saved)}. Значения не логируются и не показываются.")
            get_settings.cache_clear()
        else:
            set_flash("info", "Поля пусты — изменения не вносились.")
        st.rerun()


def render_sources_settings(settings: Settings, repo: Database) -> None:
    section_head("sources_settings", "Включайте и выключайте адаптеры, проверяйте подключение, добавляйте публичные Telegram-каналы, RSS-ленты, сабреддиты и поисковые запросы. Изменения сохраняются в config/sources.json и применяются при следующем поиске.")
    store = SourceConfigStore(settings)
    adapters = build_all_adapters(settings)

    panel_title("🧩 Встроенные адаптеры")
    st.caption("Кнопка «Проверить подключение» делает реальный запрос (limit=2), но не записывает статистику в диагностику. Реальные проверки с сохранением статуса, дат, публикаций и лидов — в разделе «🩺 Диагностика источников».")
    for key in ADAPTER_ORDER:
        adapter = adapters[key]
        enabled = store.adapter_enabled(key)
        with st.container(border=True):
            c1, c2, c3 = st.columns([2.4, 1, 1.2])
            with c1:
                st.markdown(f"**{source_icon(key)} {adapter.label}** · `{key}` · тип: `{adapter.kind}`")
                notes = {
                    "telegram": "Telethon (официальный API) или публичное веб-превью t.me/s/. Только публичные каналы/группы.",
                    "github": "Публичный Search API (Issues) + Discussions с токеном. Без токена лимит 10 поисковых запросов/мин.",
                    "reddit": "OAuth API при наличии REDDIT_CLIENT_ID/SECRET, иначе публичный архив PullPush (может отставать).",
                    "hackernews": "Algolia HN Search API; кандидаты фильтруются по коммерческим маркерам.",
                    "rss": "Пользовательские RSS/Atom-ленты (добавьте ниже); проверяется robots.txt.",
                }.get(key, "")
                st.caption(notes)
                info_policy = source_info(key)
                st.caption(f"{info_policy['icon']} Категория: {info_policy['category_label']} · {info_policy['contact']}")
                if not info_policy["main"]:
                    st.warning(f"⛔ Исключён из основного поиска. {info_policy['notes']}")
            with c2:
                def _make_toggle(k: str):
                    def _cb():
                        value = bool(st.session_state.get(f"src_enabled_{k}", True))
                        try:
                            SourceConfigStore(settings).set_enabled(k, value)
                            log_event(repo, "settings", f"Источник {k}: {'включён' if value else 'выключен'}.")
                            set_flash("success", f"Источник {adapters[k].label} {'включён' if value else 'выключен'}.")
                        except Exception as exc:
                            set_flash("error", f"Не удалось сохранить настройку: {exc}")
                    return _cb
                st.toggle("Включён", value=enabled, key=f"src_enabled_{key}", on_change=_make_toggle(key))
            with c3:
                label = "🔌 Проверить подключение"
                if st.button(label, key=f"src_check_{key}", width="stretch", disabled=not enabled):
                    with st.spinner(f"Проверяю {adapter.label} (limit=2)…"):
                        result = adapter.fetch_safe(limit=2)
                    icon, status_label = STATUS_LABELS.get(result.status, ("⚪", result.status))
                    if result.status in {"ok", "partial"}:
                        set_flash("success" if result.status == "ok" else "warning", f"{adapter.label}: {icon} {status_label}, публикаций: {len(result.posts)}. {(result.error or '')[:280]}")
                    else:
                        set_flash("error", f"{adapter.label}: {icon} {status_label}. {(result.error or '')[:400]}")
                    log_event(repo, "source_check", f"Проверка {adapter.label}: {status_label}, публикаций {len(result.posts)}. {(result.error or '')[:240]}", level="info" if result.status == "ok" else ("warning" if result.status == "partial" else "error"))
                    st.rerun()
                if key == "telegram":
                    st.caption("Вход: `python -m bidloom.cli login-telegram`")

    panel_title("➕ Добавить источник / запрос")
    tab_tg, tab_rss, tab_reddit, tab_gh, tab_hn = st.tabs(["✈️ Telegram-канал", "📰 RSS-лента", "👽 Reddit", "🐙 GitHub-запрос", "🟠 Hacker News"])
    with tab_tg:
        st.caption("Telegram-источники (публичные каналы, публичные группы, ссылки t.me/…, t.me/c/…, t.me/+…), словарь поиска, подключение аккаунта и мониторинг теперь управляются в отдельном разделе «📡 Telegram-источники».")
        try:
            tg_sources = TelegramSourceStore(repo).list_sources()
        except Exception:
            tg_sources = []
        st.caption(f"Сейчас в базе Telegram-источников: {len(tg_sources)} (включено: {sum(1 for s in tg_sources if s.enabled)}).")
        if st.button("📡 Перейти в «Telegram-источники»", key="goto_tg_sources", type="primary"):
            st.session_state["lh_nav_view"] = "telegram_sources"
            st.rerun()
    with tab_rss:
        st.caption("Лента должна отдавать RSS/Atom. Для лент-агрегаторов заказов включите «Каждая запись — заказ». Проверяется robots.txt; при 403/429 лента не обходится.")
        with st.form("lh_add_rss", border=False):
            url = st.text_input("URL ленты", placeholder="https://forum.example/rss.xml", key="add_rss_url")
            c1, c2, c3 = st.columns([2, 1, 1])
            label = c1.text_input("Название", placeholder="Например, WordPress Forum", key="add_rss_label")
            order_listing = c2.checkbox("Каждая запись — заказ", value=False, key="add_rss_order")
            allow_ai = c3.checkbox("Разрешить внешний LLM", value=True, key="add_rss_ai")
            add = st.form_submit_button("Добавить RSS-ленту")
        if add:
            try:
                entry = store.add_rss_feed(url, label, order_listing=order_listing, allow_external_ai=allow_ai)
                st.session_state.pop("src_enabled_rss", None)
                log_event(repo, "settings", f"Добавлена RSS-лента {entry['label']} ({entry['url']}).")
                set_flash("success", f"RSS-лента «{entry['label']}» добавлена. Источник RSS включён.")
            except SourceConfigError as exc:
                set_flash("error", str(exc))
            st.rerun()
        for feed in store.rss_feeds():
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"📰 **{feed['label']}** — {feed['url']}" + (" · заказы" if feed["order_listing"] else ""))
            if c2.button("Удалить", key=f"del_rss_{abs(hash(feed['url']))}", width="stretch"):
                try:
                    store.remove_rss_feed(feed["url"])
                    log_event(repo, "settings", f"Удалена RSS-лента {feed['url']}.")
                    set_flash("info", "RSS-лента удалена.")
                except SourceConfigError as exc:
                    set_flash("error", str(exc))
                st.rerun()
    with tab_reddit:
        st.caption("Сабреддит добавляется в OAuth-поиски и PullPush-запросы. Без REDDIT_CLIENT_ID/SECRET используется публичный архив PullPush (может отставать).")
        with st.form("lh_add_reddit", border=False):
            sub = st.text_input("Сабреддит", placeholder="например, smallbusiness или r/forhire", key="add_reddit_sub", label_visibility="collapsed")
            add = st.form_submit_button("Добавить сабреддит")
        if add:
            try:
                name = store.add_reddit_subreddit(sub)
                st.session_state.pop("src_enabled_reddit", None)
                log_event(repo, "settings", f"Добавлен сабреддит r/{name}.")
                set_flash("success", f"r/{name} добавлен. Источник Reddit включён.")
            except SourceConfigError as exc:
                set_flash("error", str(exc))
            st.rerun()
        for name in store.reddit_subreddits():
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"👽 `r/{name}`")
            if c2.button("Удалить", key=f"del_reddit_{name}", width="stretch"):
                try:
                    store.remove_reddit_subreddit(name)
                    log_event(repo, "settings", f"Удалён сабреддит r/{name}.")
                    set_flash("info", f"r/{name} удалён.")
                except SourceConfigError as exc:
                    set_flash("error", str(exc))
                st.rerun()
    with tab_gh:
        st.caption("Синтаксис поиска GitHub Issues. Пример: `\"looking for a developer\" in:title is:issue is:open`. Без GITHUB_TOKEN — общий лимит 10 поисковых запросов/мин.")
        with st.form("lh_add_gh", border=False):
            q = st.text_input("Поисковый запрос GitHub", placeholder='"looking for a developer" in:title is:issue is:open', key="add_gh_query")
            c1, c2 = st.columns([3, 1])
            label = c1.text_input("Короткая метка", placeholder="developers", key="add_gh_label", label_visibility="collapsed")
            add = c2.form_submit_button("Добавить запрос", width="stretch")
        if add:
            try:
                entry = store.add_github_query(q, label)
                st.session_state.pop("src_enabled_github", None)
                log_event(repo, "settings", f"Добавлен GitHub-запрос: {entry['q']}")
                set_flash("success", "GitHub-запрос добавлен.")
            except SourceConfigError as exc:
                set_flash("error", str(exc))
            st.rerun()
        for item in store.github_queries():
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"🐙 `{item['q']}`" + (f" · {item['label']}" if item["label"] else ""))
            if c2.button("Удалить", key=f"del_gh_{abs(hash(item['q']))}", width="stretch"):
                try:
                    store.remove_github_query(item["q"])
                    log_event(repo, "settings", f"Удалён GitHub-запрос: {item['q']}")
                    set_flash("info", "GitHub-запрос удалён.")
                except SourceConfigError as exc:
                    set_flash("error", str(exc))
                st.rerun()
    with tab_hn:
        st.caption("Поисковые фразы Algolia HN API. HN часто содержит обсуждения и SEEKING WORK; коммерческие заказы появляются редко, но кандидаты проверяются фильтром.")
        with st.form("lh_add_hn", border=False):
            q = st.text_input("Запрос HN", placeholder="need a telegram bot", key="add_hn_query", label_visibility="collapsed")
            add = st.form_submit_button("Добавить запрос")
        if add:
            try:
                added = store.add_hn_query(q)
                st.session_state.pop("src_enabled_hackernews", None)
                log_event(repo, "settings", f"Добавлен HN-запрос: {added}")
                set_flash("success", "HN-запрос добавлен.")
            except SourceConfigError as exc:
                set_flash("error", str(exc))
            st.rerun()
        for q in store.hn_queries():
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"🟠 `{q}`")
            if c2.button("Удалить", key=f"del_hn_{abs(hash(q))}", width="stretch"):
                try:
                    store.remove_hn_query(q)
                    log_event(repo, "settings", f"Удалён HN-запрос: {q}")
                    set_flash("info", "HN-запрос удалён.")
                except SourceConfigError as exc:
                    set_flash("error", str(exc))
                st.rerun()

    panel_title("🔐 Ключи и доступы (.env)")
    with st.expander("Настроить API-ключи, Telegram, GitHub, Reddit и уведомления", expanded=False):
        _env_fields_form(repo, settings)


# ---------------------------------------------------------------------------
# AI / notification settings
# ---------------------------------------------------------------------------

def render_ai_settings(settings: Settings, repo: Database) -> None:
    section_head("ai_settings", "Настройки AI-анализа, ответов и уведомлений. Пороги и модель сохраняются в SQLite и применяются при следующем поиске; API-ключ хранится только в .env.")
    notify_cfg = get_notify_config(repo, settings)
    current_cfg = {
        "min_score_to_show": settings.min_score_to_show, "min_score_for_reply": settings.min_score_for_reply,
        "max_posts_per_run": settings.max_posts_per_run, "llm_enabled": settings.llm_enabled,
        "llm_base_url": settings.llm_base_url, "llm_model": settings.llm_model, "llm_timeout": settings.llm_timeout,
        "llm_max_calls_per_run": settings.llm_max_calls_per_run, "llm_temperature": settings.llm_temperature,
        "llm_force_all_candidates": settings.llm_force_all_candidates, "user_display_name": settings.user_display_name,
        "user_telegram": settings.user_telegram, "user_email": settings.user_email,
        "user_portfolio_url": settings.user_portfolio_url, "feedback_learning_enabled": settings.feedback_learning_enabled,
        "feedback_min_feature_samples": settings.feedback_min_feature_samples, "feedback_max_adjustment": settings.feedback_max_adjustment,
    }

    tab_ai, tab_identity, tab_learning, tab_notify = st.tabs(["🧠 Qwen и пороги", "✍️ Подпись в ответах", "📊 Обучение", "📨 Уведомления"])

    with tab_ai:
        with st.form("lh_ai_form"):
            st.markdown("**Порог и очереди**")
            c1, c2, c3 = st.columns(3)
            with c1:
                min_show = st.number_input("Порог показа в очередях", min_value=0.0, max_value=100.0, value=float(current_cfg["min_score_to_show"]), step=1.0, key="ai_min_show")
            with c2:
                min_reply = st.number_input("Минимальная оценка для AI-ответа", min_value=0.0, max_value=100.0, value=float(current_cfg["min_score_for_reply"]), step=1.0, key="ai_min_reply")
            with c3:
                max_posts = st.number_input("Лимит новых публикаций за запуск", min_value=1, max_value=2000, value=int(current_cfg["max_posts_per_run"]), step=10, key="ai_max_posts")
            st.caption("Оценка 75+ — перспективный заказ; 50–74 — требует проверки. Рабочие очереди требуют коммерческий заказ + выполнимость ≥ 35% (лучшие — ≥ 45% и оценка ≥ 75).")

            st.markdown("**Qwen / совместимая LLM**")
            llm_enabled = st.toggle("Включить Qwen-анализ и Qwen-ответы", value=bool(current_cfg["llm_enabled"]), key="ai_llm_enabled")
            c1, c2, c3 = st.columns(3)
            with c1:
                base_url = st.text_input("LLM_BASE_URL", value=current_cfg["llm_base_url"], key="ai_base_url")
            with c2:
                model = st.text_input("LLM_MODEL", value=current_cfg["llm_model"], key="ai_model")
            with c3:
                timeout = st.number_input("Таймаут, сек", min_value=5.0, max_value=600.0, value=float(current_cfg["llm_timeout"]), step=5.0, key="ai_timeout")
            c4, c5, c6 = st.columns(3)
            with c4:
                max_calls = st.number_input("Максимум вызовов Qwen за запуск", min_value=0, max_value=200, value=int(current_cfg["llm_max_calls_per_run"]), step=1, key="ai_max_calls")
            with c5:
                temperature = st.number_input("Температура", min_value=0.0, max_value=2.0, value=float(current_cfg["llm_temperature"]), step=0.05, format="%.2f", key="ai_temp")
            with c6:
                force_all = st.toggle("Анализировать все кандидаты (без предфильтра)", value=bool(current_cfg["llm_force_all_candidates"]), key="ai_force_all")
            api_key = st.text_input("LLM_API_KEY (необязательно; сохраняется только в .env)", type="password", placeholder="оставьте пустым, чтобы не менять", key="ai_api_key")
            st.caption(f"Ключ LLM: {'задан в .env' if settings.llm_api_key else 'не задан'}. Для локальной Ollama ключ может быть любым непустым (например, ollama). При недоступности Qwen автоматически используется локальный эвристический анализ.")
            if settings.llm_enabled:
                st.info(f"Активный режим: Qwen ({settings.llm_model} @ {settings.llm_base_url}) с автоматическим fallback на локальную эвристику при ошибке/недоступности API.")
            else:
                st.info("Активный режим: локальная эвристика без внешнего API (Qwen выключен).")
            submitted = st.form_submit_button("💾 Сохранить настройки AI", type="primary")
        if submitted:
            try:
                if base_url.strip() and not base_url.strip().startswith(("http://", "https://")):
                    raise ValueError("LLM_BASE_URL должен начинаться с http:// или https://")
                save_config_overrides(repo, {
                    "min_score_to_show": float(min_show), "min_score_for_reply": float(min_reply),
                    "max_posts_per_run": int(max_posts), "llm_enabled": bool(llm_enabled),
                    "llm_base_url": base_url.strip(), "llm_model": model.strip(), "llm_timeout": float(timeout),
                    "llm_max_calls_per_run": int(max_calls), "llm_temperature": float(temperature),
                    "llm_force_all_candidates": bool(force_all),
                })
                saved_secret = ""
                if (api_key or "").strip():
                    write_env_value("LLM_API_KEY", api_key.strip())
                    saved_secret = " Ключ LLM сохранён в .env."
                    get_settings.cache_clear()
                log_event(repo, "settings", "Сохранены настройки AI/Qwen и порогов.")
                set_flash("success", f"Настройки AI сохранены и применятся при следующем поиске.{saved_secret}")
            except Exception as exc:
                set_flash("error", f"Не удалось сохранить настройки AI: {type(exc).__name__}: {truncate(str(exc), 200)}")
            st.rerun()
        with st.expander("🔌 Проверить подключение Qwen сейчас", expanded=False):
            st.caption("Реальный тестовый запрос к настроенной LLM (1 короткий вызов). Ключ берётся из .env, параметры — из текущих настроек.")
            if st.button("Проверить Qwen", key="lh_check_qwen"):
                if not settings.llm_enabled:
                    set_flash("warning", "Qwen выключен. Включите и сохраните настройки AI перед проверкой.")
                else:
                    client = QwenClient.from_settings(settings)
                    try:
                        with st.spinner("Отправляю тестовый запрос к Qwen…"):
                            answer = client.chat([{"role": "user", "content": "Ответь одним словом: ok"}], max_tokens=8, temperature=0.0)
                        log_event(repo, "source_check", f"Проверка Qwen: успешно, модель {client.model}.")
                        set_flash("success", f"Qwen ответила: «{truncate(answer, 80)}». Модель: {client.model}.")
                    except QwenError as exc:
                        log_event(repo, "source_check", f"Проверка Qwen не удалась: {truncate(str(exc), 240)}", level="error")
                        set_flash("error", f"Qwen недоступна: {truncate(str(exc), 300)}")
                st.rerun()

    with tab_identity:
        st.caption("Эти данные используются только для подписи в конце AI-ответа. Если поля пусты — ответ не подписывается. Система не придумывает имя, контакты, опыт или портфолио.")
        with st.form("lh_identity_form"):
            name = st.text_input("Имя для подписи (USER_DISPLAY_NAME)", value=current_cfg["user_display_name"], key="ai_user_name")
            c1, c2 = st.columns(2)
            with c1:
                tg = st.text_input("Telegram (USER_TELEGRAM)", value=current_cfg["user_telegram"], placeholder="@username", key="ai_user_tg")
            with c2:
                email = st.text_input("Email (USER_EMAIL)", value=current_cfg["user_email"], key="ai_user_email")
            portfolio = st.text_input("Портфолио / сайт (USER_PORTFOLIO_URL)", value=current_cfg["user_portfolio_url"], key="ai_user_portfolio")
            submitted = st.form_submit_button("💾 Сохранить подпись")
        if submitted:
            try:
                for field, value in (("user_portfolio_url", portfolio.strip()), ("user_telegram", tg.strip()), ("user_email", email.strip())):
                    if value and field == "user_portfolio_url" and not value.startswith(("http://", "https://")):
                        raise ValueError("Портфолио должно начинаться с http:// или https://")
                save_config_overrides(repo, {
                    "user_display_name": name.strip(), "user_telegram": tg.strip(),
                    "user_email": email.strip(), "user_portfolio_url": portfolio.strip(),
                })
                log_event(repo, "settings", "Сохранена подпись для AI-ответов.")
                set_flash("success", "Подпись сохранена. Она появится только в новых/перегенерированных ответах.")
            except Exception as exc:
                set_flash("error", f"Не удалось сохранить подпись: {type(exc).__name__}: {truncate(str(exc), 200)}")
            st.rerun()

    with tab_learning:
        st.caption("Локальное обучение на ваших отзывах: подходящий/неподходящий заказ, удалось связаться, получен ответ, заказ, оплата. Все данные остаются в SQLite.")
        with st.form("lh_learning_form"):
            enabled = st.toggle("Включить обучение на обратной связи", value=bool(current_cfg["feedback_learning_enabled"]), key="ai_fb_enabled")
            c1, c2 = st.columns(2)
            with c1:
                min_samples = st.number_input("Минимум отзывов для признака", min_value=1, max_value=100, value=int(current_cfg["feedback_min_feature_samples"]), step=1, key="ai_fb_min_samples")
            with c2:
                max_adj = st.number_input("Предел корректировки оценки, ±баллов", min_value=0.0, max_value=30.0, value=float(current_cfg["feedback_max_adjustment"]), step=1.0, key="ai_fb_max_adj")
            submitted = st.form_submit_button("💾 Сохранить настройки обучения")
        if submitted:
            try:
                save_config_overrides(repo, {
                    "feedback_learning_enabled": bool(enabled), "feedback_min_feature_samples": int(min_samples),
                    "feedback_max_adjustment": float(max_adj),
                })
                log_event(repo, "settings", "Сохранены настройки локального обучения.")
                set_flash("success", "Настройки обучения сохранены и применятся при следующем поиске.")
            except Exception as exc:
                set_flash("error", f"Не удалось сохранить настройки обучения: {exc}")
            st.rerun()

    with tab_notify:
        st.caption("Telegram-дайджест лучших новых заказов. Дубликаты исключены: отправленные лиды помечаются и повторно не приходят. Токен бота и chat_id задаются в «Настройках источников» → «Ключи и доступы».")
        errors_adapters = build_all_adapters(settings)
        sources_opts = {errors_adapters[k].label: k for k in ADAPTER_ORDER}
        services_opts = {SERVICE_LABELS[s.value]: s.value for s in ServiceCategory if s.value not in {"none"}}
        with st.form("lh_notify_form"):
            enabled = st.toggle("Включить Telegram-уведомления", value=bool(notify_cfg["enabled"]), key="notif_enabled")
            c1, c2, c3 = st.columns(3)
            with c1:
                min_score = st.number_input("Минимальный рейтинг лида", min_value=0.0, max_value=100.0, value=float(notify_cfg["min_score"]), step=1.0, key="notif_min_score")
            with c2:
                top_n = st.number_input("Максимум заказов в дайджесте", min_value=1, max_value=20, value=int(notify_cfg["top_n"]), step=1, key="notif_top_n")
            with c3:
                frequency = st.number_input("Частота, минут (0 = без ограничения)", min_value=0, max_value=10080, value=int(notify_cfg["frequency_minutes"]), step=5, key="notif_freq")
            sel_sources = st.multiselect("Интересующие источники (пусто = все)", list(sources_opts.keys()), default=[label for label, key in sources_opts.items() if key in notify_cfg["sources"]], key="notif_sources", placeholder="Все источники")
            sel_services = st.multiselect("Интересующие типы задач (пусто = все)", list(services_opts.keys()), default=[label for label, key in services_opts.items() if key in notify_cfg["services"]], key="notif_services", placeholder="Все типы задач")
            st.caption(f"Состояние: бот {'настроен' if settings.notify_configured else 'не настроен (укажите TELEGRAM_NOTIFY_BOT_TOKEN и TELEGRAM_NOTIFY_CHAT_ID в .env)'} · последняя отправка: {format_dt(notify_cfg.get('last_sent_at'))}.")
            submitted = st.form_submit_button("💾 Сохранить настройки уведомлений", type="primary")
        if submitted:
            try:
                save_notify_config(
                    repo, enabled=bool(enabled), min_score=float(min_score), top_n=int(top_n), frequency_minutes=int(frequency),
                    sources=[sources_opts[s] for s in sel_sources], services=[services_opts[s] for s in sel_services],
                )
                log_event(repo, "settings", "Сохранены настройки Telegram-уведомлений.")
                set_flash("success", f"Настройки уведомлений сохранены. Фильтр: рейтинг ≥ {min_score:.0f}, источники: {', '.join(sel_sources) or 'все'}, задачи: {', '.join(sel_services) or 'все'}.")
            except Exception as exc:
                set_flash("error", f"Не удалось сохранить настройки уведомлений: {exc}")
            st.rerun()
        n1, n2 = st.columns(2)
        with n1:
            if st.button("📨 Отправить тестовое уведомление", key="lh_test_notify", width="stretch", disabled=not settings.notify_configured):
                ok, error = TelegramNotifier(settings, repo).send_test()
                log_event(repo, "notifications", "Тестовое уведомление отправлено." if ok else f"Тестовое уведомление не отправлено: {error}", level="info" if ok else "error")
                set_flash("success" if ok else "error", "Тестовое уведомление отправлено." if ok else f"Не удалось отправить: {error}")
                st.rerun()
        with n2:
            if st.button("📨 Отправить дайджест сейчас (без учёта частоты)", key="lh_notify_now", width="stretch", disabled=not settings.notify_configured):
                res = TelegramNotifier(settings, repo).notify_new_leads(ignore_frequency=True)
                log_event(repo, "notifications", f"Ручной дайджест: {res.status}. {res.error or res.message}", level="info" if res.status in {"sent", "empty"} else "warning")
                set_flash("success" if res.status == "sent" else ("info" if res.status in {"empty", "skipped"} else "error"), res.message or res.error or res.status)
                st.rerun()
        if not settings.notify_configured:
            st.caption("Кнопки станут активны после сохранения TELEGRAM_NOTIFY_BOT_TOKEN и TELEGRAM_NOTIFY_CHAT_ID в .env.")


# ---------------------------------------------------------------------------
# Database management
# ---------------------------------------------------------------------------

def render_database_page(settings: Settings, repo: Database) -> None:
    section_head("database", "Резервное копирование, проверка целостности, восстановление и очистка. Перед восстановлением и полной очисткой автоматически создаётся страховая копия.")
    stats = Analytics(repo, settings).stats()
    db_size = repo.path.stat().st_size / (1024 * 1024) if repo.path.exists() else 0.0
    cards = [
        ("Размер БД", f"{db_size:.2f} МБ", str(repo.path)),
        ("Публикаций", str(stats["total_posts"]), "реальные данные источников"),
        ("Лидов", str(stats["total_posts"] - stats.get("hidden_leads", 0) - stats["archived"]), f"скрыто: {stats.get('hidden_leads', 0)} · архив: {stats['archived']}"),
        ("AI-ответов", str(stats["replies"]), "черновики не отправляются автоматически"),
        ("Событий", str(len(repo.list_events(100000))), "история операций"),
        ("Резервных копий", str(len(repo.list_backups())), "в data/backups"),
    ]
    st.html(
        '<div class="stat-grid">'
        + "".join(f'<div class="stat-card"><div class="stat-label">{esc(a)}</div><div class="stat-value">{esc(b)}</div><div class="stat-sub">{esc(c)}</div></div>' for a, b, c in cards)
        + "</div>"
    )

    panel_title("🩺 Обслуживание")
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("🔍 Проверить целостность", key="lh_db_integrity", width="stretch"):
            result = repo.integrity_check()
            log_event(repo, "maintenance", f"Проверка целостности БД: {'OK' if result['ok'] else 'ошибки'}.", level="info" if result["ok"] else "error")
            if result["ok"]:
                set_flash("success", "Проверка целостности SQLite пройдена: ok, внешние ключи в порядке.")
            else:
                set_flash("error", "Обнаружены проблемы БД: " + "; ".join(result["messages"][:5]) + (f" · FK: {len(result['foreign_key_issues'])}" if result["foreign_key_issues"] else ""))
            st.rerun()
    with c2:
        if st.button("💾 Создать резервную копию", type="primary", key="lh_db_backup", width="stretch"):
            path = repo.backup()
            log_event(repo, "maintenance", f"Создана резервная копия БД: {path.name} ({path.stat().st_size} байт).")
            set_flash("success", f"Резервная копия создана: {path} ({path.stat().st_size / 1024:.1f} КБ).")
            st.rerun()
    with c3:
        if st.button("⚡ VACUUM (сжать БД)", key="lh_db_vacuum", width="stretch"):
            repo.vacuum()
            log_event(repo, "maintenance", "Выполнен VACUUM базы данных.")
            set_flash("success", "VACUUM выполнен: файл БД сжат.")
            st.rerun()

    panel_title("💾 Резервные копии")
    backups = repo.list_backups()
    if backups:
        df = pd.DataFrame([{"Файл": b["name"], "Создана": format_dt(b["created_at"]), "Размер, КБ": round(b["size"] / 1024, 1)} for b in backups])
        st.dataframe(df, hide_index=True, width="stretch")
        chosen = st.selectbox("Выберите копию для скачивания", [b["name"] for b in backups], key="lh_db_backup_select")
        chosen_path = next(Path(b["path"]) for b in backups if b["name"] == chosen)
        try:
            st.download_button("⬇️ Скачать выбранную копию", data=chosen_path.read_bytes(), file_name=chosen_path.name, mime="application/octet-stream", key="lh_db_backup_download")
        except OSError as exc:
            st.error(f"Не удалось прочитать копию: {exc}")
    else:
        st.caption("Резервных копий пока нет. Нажмите «Создать резервную копию».")

    panel_title("♻️ Восстановление из резервной копии")
    st.caption("Восстановление заменяет текущие данные содержимым копии. Перед заменой автоматически создаётся страховая копия текущей БД. После восстановления страница обновится.")
    with st.expander("Восстановить данные", expanded=False):
        mode = st.radio("Источник копии", ["Из списка резервных копий", "Загрузить файл .db"], horizontal=True, key="lh_restore_mode")
        backup_to_restore: Path | None = None
        if mode == "Из списка резервных копий":
            if backups:
                pick = st.selectbox("Копия", [b["name"] for b in backups], key="lh_restore_pick")
                backup_to_restore = Path(next(b["path"] for b in backups if b["name"] == pick))
            else:
                st.info("Сохранённых копий нет — создайте копию или загрузите файл.")
        else:
            uploaded = st.file_uploader("Файл резервной копии Bidloom (.db)", type=["db", "sqlite", "sqlite3"], key="lh_restore_upload")
            if uploaded is not None:
                if uploaded.size > 250 * 1024 * 1024:
                    st.error("Файл слишком большой (максимум 250 МБ).")
                else:
                    st.caption(f"Файл: {uploaded.name} · {uploaded.size / 1024:.1f} КБ")
        confirm_restore = st.checkbox("Понимаю, что текущие данные будут заменены содержимым копии", key="lh_restore_confirm")
        if st.button("♻️ Восстановить из копии", disabled=not confirm_restore, key="lh_restore_btn"):
            try:
                if mode == "Загрузить файл .db":
                    if uploaded is None:
                        raise ValueError("Сначала загрузите файл резервной копии.")
                    target = repo.backups_dir() / f"uploaded_{datetime.now().strftime('%Y%m%d_%H%M%S')}.db"
                    target.write_bytes(uploaded.getvalue())
                    backup_to_restore = target
                if backup_to_restore is None:
                    raise ValueError("Резервная копия не выбрана.")
                info = repo.restore_backup(backup_to_restore)
                log_event(repo, "maintenance", f"БД восстановлена из {Path(info['restored_from']).name}; страховая копия: {Path(info['safety_backup']).name}.")
                set_flash("success", f"База восстановлена из {Path(info['restored_from']).name}. Публикаций: {info['posts']}, лидов: {info['leads']}. Страховая копия: {Path(info['safety_backup']).name}.")
            except Exception as exc:
                log_event(repo, "maintenance", f"Ошибка восстановления БД: {type(exc).__name__}: {truncate(str(exc), 240)}", level="error")
                set_flash("error", f"Не удалось восстановить БД: {type(exc).__name__}: {truncate(str(exc), 250)}")
            st.rerun()

    panel_title("⚠️ Опасные операции")
    with st.expander("Очистка и удаление данных", expanded=False):
        st.caption("Перед удалением архивных лидов и полной очисткой автоматически создаётся резервная копия в data/backups.")
        archived_count = stats["archived"]
        c1, c2 = st.columns(2)
        with c1:
            confirm_arch = st.checkbox(f"Подтверждаю удаление архивных лидов ({archived_count})", key="lh_delete_arch_confirm")
            if st.button("🗑 Удалить архивные лиды", disabled=not confirm_arch or archived_count == 0, key="lh_delete_arch", width="stretch"):
                deleted = repo.delete_archived_leads()
                log_event(repo, "maintenance", f"Удалено архивных публикаций: {deleted}.")
                set_flash("success", f"Удалено архивных публикаций: {deleted}.")
                st.rerun()
        with c2:
            typed = st.text_input("Для полной очистки введите УДАЛИТЬ", key="lh_reset_typed", placeholder="УДАЛИТЬ")
            confirm_reset = st.checkbox("Понимаю: все лиды, ответы и отзывы будут удалены (настройки сохранятся). Резервная копия будет создана.", key="lh_reset_confirm")
            if st.button("☠️ Удалить все лиды и публикации", disabled=not (confirm_reset and typed.strip() == "УДАЛИТЬ"), key="lh_reset_all", width="stretch"):
                backup_path = repo.reset_all_data(keep_settings=True)
                log_event(repo, "maintenance", f"Полная очистка лидов и публикаций. Резервная копия: {backup_path.name}.")
                set_flash("success", f"Все лиды и публикации удалены. Настройки сохранены. Резервная копия: {backup_path}")
                st.rerun()
        st.markdown("---")
        st.caption("Очистка только истории (события, запуски, уведомления) доступна в разделе «История».")
        if st.button("🧹 Очистить историю (без удаления лидов)", key="lh_db_clear_history"):
            counts = repo.clear_history()
            log_event(repo, "maintenance", f"История очищена из раздела БД: {counts}.")
            set_flash("success", f"История очищена. Лиды сохранены. Удалено: {counts}.")
            st.rerun()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    st.html(CSS)
    base_settings = get_settings()
    base_settings.ensure_dirs()
    repo = Database(base_settings.resolved_db_path)
    settings = live_settings(repo)
    learner = get_learner(settings, repo)
    stats = Analytics(repo, settings).stats()
    counts = repo.view_counts(min_show=settings.min_score_to_show, best_min=BEST_MIN_SCORE)
    try:
        counts["telegram_sources"] = TelegramSourceStore(repo).count()
    except Exception:
        counts["telegram_sources"] = 0
    job_status = get_job_manager().status()
    error_count = len(repo.list_events(1000, errors_only=True))

    view = render_sidebar(settings, repo, counts, stats, error_count)
    hero(counts, stats, job_status)
    show_flash()

    try:
        if view == "dashboard":
            render_dashboard(settings, repo, learner, counts, stats)
        elif view == "telegram_sources":
            render_telegram_sources_page(settings, repo)
        elif view == "telegram":
            render_telegram_leads_page(settings, repo, learner)
        elif view == "sources_diag":
            render_sources_diagnostics(settings, repo)
        elif view in {
            "best_direct", "today", "budget", "ru", "en", "budget_rub", "budget_usd",
            "no_budget", "no_contact", "old", "all", "best", "other", "favorites", "replies",
        }:
            render_standard_list(view, settings, repo, learner, best=(view == "best"))
        elif view == "search":
            render_search_page(settings, repo, learner)
        elif view == "filters":
            render_filters_page(settings, repo, learner)
        elif view == "history":
            render_history(repo)
        elif view == "stats":
            render_stats(settings, repo, learner, stats)
        elif view == "sources_settings":
            render_sources_settings(settings, repo)
        elif view == "ai_settings":
            render_ai_settings(settings, repo)
        elif view == "errors":
            render_errors(settings, repo)
        elif view == "database":
            render_database_page(settings, repo)
        else:
            empty_state("❔", "Раздел не найден", "Выберите раздел в боковой панели.")
    except Exception as exc:  # never hide errors from the user
        log_event(repo, "ui", f"Ошибка раздела «{NAV_HEADINGS.get(view, view)}»: {type(exc).__name__}: {truncate(str(exc), 500)}", level="error")
        st.error(f"Ошибка раздела «{NAV_HEADINGS.get(view, view)}»: {type(exc).__name__}: {truncate(str(exc), 400)}. Запись добавлена в «Журнал ошибок».")
        with st.expander("Технические детали", expanded=False):
            import traceback

            st.code("".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-4000:], language="text")


if __name__ == "__main__":
    main()
