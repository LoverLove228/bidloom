"""Domain models shared by adapters, AI pipeline, storage and UI."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .utils import ensure_utc, utcnow


class Urgency(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNKNOWN = "unknown"


class Complexity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class LeadStatus(str, Enum):
    NEW = "new"
    PROCESSED = "processed"
    ARCHIVED = "archived"
    HIDDEN = "hidden"
    EXCLUDED = "excluded"


class LeadType(str, Enum):
    """What kind of publication this is. Only ORDER is a commercial lead."""

    ORDER = "order"
    VACANCY = "vacancy"
    FREE_HELP = "free_help"
    IDEA = "idea"
    AD = "ad"
    SPAM = "spam"
    EDUCATIONAL = "educational"
    COLLABORATION = "collaboration"
    CLOSED = "closed"
    DISCUSSION = "discussion"
    SELLER_OFFER = "seller_offer"
    UNKNOWN = "unknown"


LEAD_TYPE_LABELS: dict[str, str] = {
    LeadType.ORDER.value: "Коммерческий заказ",
    LeadType.VACANCY.value: "Вакансия / работа в штат",
    LeadType.FREE_HELP.value: "Просьба о бесплатной помощи",
    LeadType.IDEA.value: "Обсуждение идеи",
    LeadType.AD.value: "Реклама / контент-маркетинг",
    LeadType.SPAM.value: "Спам / недопустимая задача",
    LeadType.EDUCATIONAL.value: "Учебный вопрос",
    LeadType.COLLABORATION.value: "Предложение сотрудничества",
    LeadType.CLOSED.value: "Заказ уже закрыт",
    LeadType.DISCUSSION.value: "Обсуждение / вопрос",
    LeadType.SELLER_OFFER.value: "Предложение услуг исполнителя",
    LeadType.UNKNOWN.value: "Не классифицировано",
}

LEAD_TYPE_ICONS: dict[str, str] = {
    LeadType.ORDER.value: "💼",
    LeadType.VACANCY.value: "🧑‍💻",
    LeadType.FREE_HELP.value: "🆓",
    LeadType.IDEA.value: "💡",
    LeadType.AD.value: "📣",
    LeadType.SPAM.value: "🚫",
    LeadType.EDUCATIONAL.value: "🎓",
    LeadType.COLLABORATION.value: "🤝",
    LeadType.CLOSED.value: "🔒",
    LeadType.DISCUSSION.value: "💬",
    LeadType.SELLER_OFFER.value: "🙋",
    LeadType.UNKNOWN.value: "❔",
}


class ContactStatus(str, Enum):
    DIRECT = "direct"
    REPLY = "reply"
    EMAIL = "email"
    FORM = "form"
    NOT_FOUND = "not_found"


CONTACT_STATUS_LABELS: dict[str, str] = {
    ContactStatus.DIRECT.value: "Можно написать напрямую",
    ContactStatus.REPLY.value: "Можно ответить на публикацию",
    ContactStatus.EMAIL.value: "Есть публичный email",
    ContactStatus.FORM.value: "Есть форма связи",
    ContactStatus.NOT_FOUND.value: "Контакт не найден",
}

CONTACT_STATUS_ICONS: dict[str, str] = {
    ContactStatus.DIRECT.value: "💬",
    ContactStatus.REPLY.value: "↩️",
    ContactStatus.EMAIL.value: "✉️",
    ContactStatus.FORM.value: "📝",
    ContactStatus.NOT_FOUND.value: "❔",
}


class ReplyStyle(str, Enum):
    SHORT = "short"
    DETAILED = "detailed"
    BUSINESS = "business"
    FRIENDLY = "friendly"


REPLY_STYLE_LABELS: dict[str, str] = {
    ReplyStyle.SHORT.value: "Короткий",
    ReplyStyle.DETAILED.value: "Подробный",
    ReplyStyle.BUSINESS.value: "Деловой",
    ReplyStyle.FRIENDLY.value: "Дружелюбный",
}

# Heuristic country labels (ISO 3166-1 alpha-2) for country filters.
COUNTRY_LABELS: dict[str, str] = {
    "RU": "Россия", "UA": "Украина", "KZ": "Казахстан", "BY": "Беларусь",
    "GE": "Грузия", "AM": "Армения", "AZ": "Азербайджан", "UZ": "Узбекистан",
    "KG": "Кыргызстан", "MD": "Молдова", "PL": "Польша", "DE": "Германия",
    "US": "США", "GB": "Великобритания", "CA": "Канада", "AU": "Австралия",
    "IN": "Индия", "PK": "Пакистан", "IL": "Израиль", "TR": "Турция",
    "AE": "ОАЭ", "ES": "Испания", "IT": "Италия", "FR": "Франция",
    "NL": "Нидерланды", "SE": "Швеция", "CH": "Швейцария", "CY": "Кипр",
    "RS": "Сербия", "ME": "Черногория", "LV": "Латвия", "LT": "Литва",
    "EE": "Эстония", "FI": "Финляндия", "CZ": "Чехия", "RO": "Румыния",
    "BG": "Болгария", "HU": "Венгрия", "PT": "Португалия", "AT": "Австрия",
    "BE": "Бельгия", "DK": "Дания", "NO": "Норвегия", "IE": "Ирландия",
    "JP": "Япония", "KR": "Южная Корея", "SG": "Сингапур", "BR": "Бразилия",
    "MX": "Мексика", "AR": "Аргентина", "ZA": "ЮАР", "NG": "Нигерия",
    "EG": "Египет", "SA": "Саудовская Аравия", "VN": "Вьетнам", "TH": "Таиланд",
    "ID": "Индонезия", "PH": "Филиппины", "MY": "Малайзия", "CN": "Китай",
    "HK": "Гонконг", "TW": "Тайвань", "NZ": "Новая Зеландия", "CL": "Чили",
}
UNKNOWN_COUNTRY = "unknown"


class FeedbackKind(str, Enum):
    SUITABLE = "suitable"
    UNSUITABLE = "unsuitable"
    CONTACTED = "contacted"
    REPLIED = "replied"
    WON = "won"
    PAID = "paid"


class ServiceCategory(str, Enum):
    TELEGRAM_BOT = "telegram_bot"
    AI_AGENT = "ai_agent"
    AUTOMATION = "automation"
    PYTHON = "python"
    WEB = "web"
    ECOMMERCE = "ecommerce"
    PARSER = "parser"
    BUGFIX = "bugfix"
    SAAS = "saas"
    DOCS = "docs"
    API = "api"
    TABLES = "tables"
    OTHER = "other"
    NONE = "none"


SERVICE_LABELS: dict[str, str] = {
    ServiceCategory.TELEGRAM_BOT.value: "Telegram-бот",
    ServiceCategory.AI_AGENT.value: "AI-агент",
    ServiceCategory.AUTOMATION.value: "Автоматизация бизнеса",
    ServiceCategory.PYTHON.value: "Python-разработка",
    ServiceCategory.WEB.value: "Сайт / веб-разработка",
    ServiceCategory.ECOMMERCE.value: "Интернет-магазин",
    ServiceCategory.PARSER.value: "Парсер",
    ServiceCategory.BUGFIX.value: "Исправление ошибок",
    ServiceCategory.SAAS.value: "MVP / SaaS",
    ServiceCategory.DOCS.value: "Обработка документов",
    ServiceCategory.API.value: "Интеграция API",
    ServiceCategory.TABLES.value: "Автоматизация таблиц",
    ServiceCategory.OTHER.value: "Разработка под задачу",
    ServiceCategory.NONE.value: "Не определена",
}

FEEDBACK_LABELS: dict[str, str] = {
    FeedbackKind.SUITABLE.value: "✅ Подходящий заказ",
    FeedbackKind.UNSUITABLE.value: "❌ Неподходящий заказ",
    FeedbackKind.CONTACTED.value: "✉️ Удалось связаться",
    FeedbackKind.REPLIED.value: "💬 Получен ответ",
    FeedbackKind.WON.value: "🤝 Получен заказ",
    FeedbackKind.PAID.value: "💰 Получена оплата",
}

FEEDBACK_WEIGHTS: dict[str, float] = {
    FeedbackKind.SUITABLE.value: 1.0,
    FeedbackKind.UNSUITABLE.value: -1.0,
    FeedbackKind.CONTACTED.value: 0.5,
    FeedbackKind.REPLIED.value: 0.75,
    FeedbackKind.WON.value: 1.5,
    FeedbackKind.PAID.value: 2.0,
}


class RawPost(BaseModel):
    """Normalized publication produced by a source adapter."""

    model_config = ConfigDict(extra="ignore")

    source: str
    source_label: str
    external_id: str
    url: str
    title: str = ""
    body: str = ""
    published_at: datetime | None = None
    fetched_at: datetime = Field(default_factory=utcnow)
    author_name: str | None = None
    author_username: str | None = None
    author_url: str | None = None
    community: str | None = None
    language: str | None = None
    is_order_listing: bool = False
    allow_external_ai: bool = True
    raw: dict[str, Any] = Field(default_factory=dict)

    @field_validator("published_at", "fetched_at")
    @classmethod
    def _tz(cls, value: datetime | None) -> datetime | None:
        return ensure_utc(value)

    @property
    def full_text(self) -> str:
        title = (self.title or "").strip()
        body = (self.body or "").strip()
        if title and body and title.lower() not in body.lower()[: len(title) + 10]:
            return f"{title}\n\n{body}"
        return body or title


class ContactMethod(BaseModel):
    kind: Literal["telegram", "email", "profile", "reply", "website", "form"]
    label: str
    value: str
    url: str | None = None
    is_public: bool = True
    origin: Literal["post", "profile", "platform"] = "post"


class ContactInfo(BaseModel):
    author_name: str | None = None
    username: str | None = None
    profile_url: str | None = None
    primary_method: str = "Ответить в исходном обсуждении"
    reply_url: str | None = None
    # True only when replying to the author is actually available in the source
    # (public Telegram group message, forum thread with open replies, ...).
    reply_possible: bool = False
    methods: list[ContactMethod] = Field(default_factory=list)

    @property
    def has_direct_contact(self) -> bool:
        return any(m.kind in {"telegram", "email", "profile", "form"} for m in self.methods)

    @property
    def contact_status(self) -> str:
        """One of ContactStatus values, derived only from public methods."""
        kinds = {m.kind for m in self.methods}
        if "telegram" in kinds or "profile" in kinds:
            return ContactStatus.DIRECT.value
        if "email" in kinds:
            return ContactStatus.EMAIL.value
        if "form" in kinds:
            return ContactStatus.FORM.value
        if "reply" in kinds and self.reply_possible:
            return ContactStatus.REPLY.value
        return ContactStatus.NOT_FOUND.value

    @property
    def contact_status_label(self) -> str:
        return CONTACT_STATUS_LABELS.get(self.contact_status, CONTACT_STATUS_LABELS[ContactStatus.NOT_FOUND.value])

    def copy_value(self) -> str:
        """Best public contact value to copy. Never invents anything."""
        for kind in ("telegram", "email", "form", "profile"):
            for method in self.methods:
                if method.kind == kind:
                    return method.value or method.url or ""
        if self.reply_url:
            return self.reply_url
        return ""

    @property
    def contactability(self) -> float:
        """0..1 heuristic used by the scorer."""
        value = 0.0
        kinds = {m.kind for m in self.methods}
        if kinds & {"telegram", "email"}:
            value = 1.0
        elif "form" in kinds:
            value = 0.92
        elif "profile" in kinds:
            value = 0.82
        elif "reply" in kinds and self.reply_possible:
            value = 0.58
        else:
            value = 0.15
        if self.reply_url and value < 0.95 and value > 0.15:
            value = min(1.0, value + 0.08)
        return round(value, 3)

    def summary(self) -> str:
        if self.methods:
            return self.primary_method
        return "Ответить в исходном обсуждении"


class BudgetInfo(BaseModel):
    stated: bool = False
    min: float | None = None
    max: float | None = None
    currency: str | None = None
    evidence: str | None = None


class RevenueEstimate(BaseModel):
    min: float | None = None
    max: float | None = None
    currency: str | None = None
    rationale: str = ""


class LeadAnalysis(BaseModel):
    """Result of AI / heuristic analysis of a publication."""

    is_commercial_request: bool = False
    lead_type: LeadType = LeadType.UNKNOWN
    direct_contact: bool = False
    country: str | None = None
    intent_score: float = 0.0
    specificity_score: float = 0.0
    service_category: ServiceCategory = ServiceCategory.NONE
    service_label: str = SERVICE_LABELS[ServiceCategory.NONE.value]
    task_summary: str = ""
    # Extracted only when explicitly stated in the publication (never invented).
    specialist: str | None = None
    deadline: str | None = None
    requirements: list[str] = Field(default_factory=list)
    budget: BudgetInfo = Field(default_factory=BudgetInfo)
    paid_signal: bool = False
    urgency: Urgency = Urgency.UNKNOWN
    urgency_score: float = 0.0
    complexity: Complexity = Complexity.MEDIUM
    feasibility_score: float = 0.0
    estimated_revenue: RevenueEstimate = Field(default_factory=RevenueEstimate)
    recommended_service: str = SERVICE_LABELS[ServiceCategory.NONE.value]
    language: str = "other"
    facts: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    red_flags: list[str] = Field(default_factory=list)
    reasoning: str = ""
    analyzer: str = "heuristics"
    confidence: float = 0.5
    llm_candidate: bool = False

    @field_validator("intent_score", "specificity_score", "urgency_score", "feasibility_score", "confidence")
    @classmethod
    def _clamp01(cls, value: float) -> float:
        return max(0.0, min(1.0, float(value)))


class ScoreBreakdown(BaseModel):
    intent: float = 0.0
    specificity: float = 0.0
    budget: float = 0.0
    freshness: float = 0.0
    contactability: float = 0.0
    competition: float = 0.0
    feasibility: float = 0.0
    deal_probability: float = 0.0
    feedback_adjustment: float = 0.0
    penalty: float = 0.0
    base_total: float = 0.0
    total: float = 0.0
    explanations: list[str] = Field(default_factory=list)


class ReplyDraft(BaseModel):
    id: int | None = None
    lead_id: int
    language: str = "ru"
    body: str = ""
    generator: str = "template"
    style: str = ReplyStyle.DETAILED.value
    is_user_edited: bool = False
    created_at: datetime | None = None
    updated_at: datetime | None = None


class ReplyVariant(BaseModel):
    lead_id: int
    style: str = ReplyStyle.DETAILED.value
    language: str = "ru"
    body: str = ""
    generator: str = "template"
    updated_at: datetime | None = None


class FeedbackRecord(BaseModel):
    id: int | None = None
    lead_id: int
    kind: FeedbackKind
    note: str = ""
    weight: float = 0.0
    created_at: datetime | None = None


class LeadCard(BaseModel):
    """Joined view of a post, its analysis, contact, reply and feedback."""

    model_config = ConfigDict(from_attributes=True)

    id: int  # lead id
    post_id: int
    source: str
    source_label: str
    external_id: str
    url: str
    canonical_url: str
    title: str
    body: str
    author_name: str | None = None
    author_username: str | None = None
    author_url: str | None = None
    community: str | None = None
    published_at: datetime | None = None
    fetched_at: datetime | None = None
    detected_language: str | None = None
    is_order_listing: bool = False
    allow_external_ai: bool = True

    score: float = 0.0
    base_score: float = 0.0
    score_breakdown: dict[str, Any] = Field(default_factory=dict)
    feedback_adjustment: float = 0.0
    is_commercial: bool = False
    lead_type: str = LeadType.UNKNOWN.value
    direct_contact: bool = False
    country: str | None = None
    contact_status: str = ContactStatus.NOT_FOUND.value
    budget_rub_estimate: float | None = None
    service_category: str = ServiceCategory.NONE.value
    service_label: str = SERVICE_LABELS[ServiceCategory.NONE.value]
    task_summary: str = ""
    specialist: str | None = None
    deadline: str | None = None
    requirements: list[str] = Field(default_factory=list)
    intent_score: float = 0.0
    specificity_score: float = 0.0
    budget_stated: bool = False
    budget_min: float | None = None
    budget_max: float | None = None
    budget_currency: str | None = None
    budget_evidence: str | None = None
    urgency: str = Urgency.UNKNOWN.value
    urgency_score: float = 0.0
    complexity: str = Complexity.MEDIUM.value
    feasibility_score: float = 0.0
    estimated_revenue_min: float | None = None
    estimated_revenue_max: float | None = None
    estimated_revenue_currency: str | None = None
    recommended_service: str = ""
    language: str = "other"
    facts: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    red_flags: list[str] = Field(default_factory=list)
    reasoning: str = ""
    analyzer: str = "heuristics"
    confidence: float = 0.0
    contact: ContactInfo = Field(default_factory=ContactInfo)

    status: str = LeadStatus.NEW.value
    is_favorite: bool = False
    discovered_at: datetime | None = None
    processed_at: datetime | None = None
    archived_at: datetime | None = None
    notified_at: datetime | None = None

    reply: ReplyDraft | None = None
    variants: list[ReplyVariant] = Field(default_factory=list)
    feedback: list[FeedbackRecord] = Field(default_factory=list)

    @property
    def score_tier(self) -> str:
        return score_tier(self.score, self.is_commercial)

    @property
    def full_text(self) -> str:
        title = (self.title or "").strip()
        body = (self.body or "").strip()
        if title and body and title.lower() not in body.lower()[: len(title) + 10]:
            return f"{title}\n\n{body}"
        return body or title


class FetchResult(BaseModel):
    source: str
    posts: list[RawPost] = Field(default_factory=list)
    status: Literal["ok", "partial", "unavailable", "disabled", "skipped"] = "ok"
    error: str | None = None
    notes: list[str] = Field(default_factory=list)
    raw_count: int = 0


SCORE_TIER_LABELS: dict[str, str] = {
    "very_high": "Очень перспективный",
    "high": "Перспективный",
    "medium": "Требует проверки",
    "low": "Низкий приоритет",
    "non_commercial": "Не коммерческий запрос",
}
SCORE_TIER_ICONS: dict[str, str] = {
    "very_high": "🔥",
    "high": "🟢",
    "medium": "🟡",
    "low": "⚪",
    "non_commercial": "🚫",
}
SCORE_TIER_ORDER: list[str] = ["very_high", "high", "medium", "low", "non_commercial"]


def score_tier(score: float, is_commercial: bool = True) -> str:
    if not is_commercial:
        return "non_commercial"
    if score >= 90:
        return "very_high"
    if score >= 75:
        return "high"
    if score >= 50:
        return "medium"
    return "low"


class LeadFilters(BaseModel):
    """Combined filters for the UI, search page and exports."""

    query: str = ""
    sources: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    countries: list[str] = Field(default_factory=list)
    services: list[str] = Field(default_factory=list)
    lead_types: list[str] = Field(default_factory=list)
    statuses: list[str] = Field(default_factory=list)
    urgencies: list[str] = Field(default_factory=list)
    # any | stated (RUB or USD) | rub | usd | not_stated | under_10k | 10k_50k | 50k_150k | over_150k (RUB ranges)
    budget: str = "any"
    budget_min_rub: float | None = None
    budget_max_rub: float | None = None
    min_score: float | None = None
    max_score: float | None = None
    min_commercial_probability: float = 0.0  # 0..1 (intent_score)
    min_fit: float | None = None
    contact: str = "any"  # any | direct_any | direct | email | form | reply | none
    # v4 strict visibility defaults
    only_ru_en: bool = True  # hide other languages from main results
    include_unsupported_currency: bool = False  # hide EUR/GBP/UAH/... budgets
    contact_group: str = "direct"  # direct (main lists) | none ("Нет прямого контакта") | all
    include_limited_sources: bool = False  # marketplaces with bids/ratings
    fresh_days: int | None = 7  # default window: last 7 days
    older_than_days: int | None = None  # separate "old publications" section
    date_field: str = "published"  # published (COALESCE(published_at, discovered_at)) | discovered
    days: int | None = None  # explicit "within last N days" (overrides fresh_days)
    date_from: datetime | None = None
    date_to: datetime | None = None
    sort: str = "score"  # score | date | published | budget | contact | intent
    include_noncommercial: bool = False
    include_hidden: bool = False
    include_archived: bool = True
    limit: int | None = None
    offset: int = 0
