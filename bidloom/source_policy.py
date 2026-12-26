"""Source policy: which platforms are allowed in the main direct-order search.

Requirements (v4):
  * Main search uses ONLY sources where you can contact the author directly
    without ratings, reviews, paid bids or a competition among freelancers.
  * Freelance marketplaces (FL.ru, Freelancehunt, Freelancer.com) require
    responses/bids/ratings -> category "limited_contact" and are excluded from
    the main pipeline and main lists (kept for diagnostics / history only).
  * Categories:
      direct_no_rating            - Прямой контакт без рейтинга
      direct_with_registration    - Прямой контакт с дополнительной регистрацией
      limited_contact             - Контакт ограничен
      unsuitable                  - Не подходит
"""

from __future__ import annotations

from typing import Any

CATEGORY_DIRECT = "direct_no_rating"
CATEGORY_DIRECT_REG = "direct_with_registration"
CATEGORY_LIMITED = "limited_contact"
CATEGORY_UNSUITABLE = "unsuitable"

CATEGORY_LABELS: dict[str, str] = {
    CATEGORY_DIRECT: "Прямой контакт без рейтинга",
    CATEGORY_DIRECT_REG: "Прямой контакт с дополнительной регистрацией",
    CATEGORY_LIMITED: "Контакт ограничен",
    CATEGORY_UNSUITABLE: "Не подходит",
}
CATEGORY_ORDER = [CATEGORY_DIRECT, CATEGORY_DIRECT_REG, CATEGORY_LIMITED, CATEGORY_UNSUITABLE]
CATEGORY_ICONS = {
    CATEGORY_DIRECT: "🟢", CATEGORY_DIRECT_REG: "🟡", CATEGORY_LIMITED: "🟠", CATEGORY_UNSUITABLE: "🔴",
}
MAIN_CATEGORIES = {CATEGORY_DIRECT, CATEGORY_DIRECT_REG}

# Per-source metadata. "main" is True only for the first two categories.
SOURCE_POLICY: dict[str, dict[str, Any]] = {
    "telegram": {
        "category": CATEGORY_DIRECT,
        "label": "Telegram (публичные каналы и группы)",
        "contact": "Публичный @username автора (в группах) или ответ в Telegram под сообщением; email/форма из текста",
        "direct_write": "Да: личное сообщение автору или ответ в Telegram",
        "registration_required": False,
        "registration_note": "Нужен только аккаунт Telegram (бесплатно); регистрация на сторонних сайтах не нужна",
        "rating_required": False,
        "notes": "Главный источник. Читаются только беседы, к которым у аккаунта есть законный доступ.",
    },
    "reddit": {
        "category": CATEGORY_DIRECT_REG,
        "label": "Reddit",
        "contact": "Комментарий под постом или личное сообщение публичному автору (профиль u/<name>)",
        "direct_write": "Да, после входа в бесплатный аккаунт Reddit",
        "registration_required": True,
        "registration_note": "Нужен бесплатный аккаунт Reddit; отзывы/рейтинг не требуются",
        "rating_required": False,
        "notes": "Требуются REDDIT_CLIENT_ID/SECRET для официального OAuth API.",
    },
    "hackernews": {
        "category": CATEGORY_DIRECT_REG,
        "label": "Hacker News",
        "contact": "Ответ в ветке обсуждения; публичный профиль автора",
        "direct_write": "Да, ответом в ветке (нужен бесплатный аккаунт HN)",
        "registration_required": True,
        "registration_note": "Нужен бесплатный аккаунт Hacker News для ответа; рейтинг не важен",
        "rating_required": False,
        "notes": "Публичный Algolia API; заказы встречаются редко, но контакт прямой.",
    },
    "github": {
        "category": CATEGORY_DIRECT_REG,
        "label": "GitHub Issues / Discussions",
        "contact": "Комментарий в issue/обсуждении, публичный профиль автора",
        "direct_write": "Да, комментарием или через профиль (нужен бесплатный аккаунт GitHub)",
        "registration_required": True,
        "registration_note": "Нужен бесплатный аккаунт GitHub для комментария; отзывы/рейтинг не требуются",
        "rating_required": False,
        "notes": "Без GITHUB_TOKEN — лимит 10 поисковых запросов/мин; Discussions требуют токен.",
    },
    "rss": {
        "category": CATEGORY_DIRECT,
        "label": "Произвольные RSS/Atom-ленты",
        "contact": "Контакты из текста публикации: Telegram, email, форма, публичный профиль",
        "direct_write": "Да, если в публикации указан прямой контакт; иначе — раздел «Нет прямого контакта»",
        "registration_required": False,
        "registration_note": "Зависит от публикации: email/Telegram — без регистрации",
        "rating_required": False,
        "notes": "Вы добавляете ленты самостоятельно; проверяется robots.txt.",
    },
    "fl_ru": {
        "category": CATEGORY_LIMITED,
        "label": "FL.ru (биржа фриланса)",
        "contact": "Только отклик на бирже; прямой контакт с автором недоступен",
        "direct_write": "Нет: отклик внутри платформы, автор выбирает среди исполнителей",
        "registration_required": True,
        "registration_note": "Нужна регистрация на бирже и отклик; часто платные отклики/лимиты",
        "rating_required": True,
        "notes": "Исключён из основного поиска: конкуренция откликов, рейтинг/отзывы, нет прямого контакта.",
    },
    "freelancehunt": {
        "category": CATEGORY_LIMITED,
        "label": "Freelancehunt (биржа фриланса)",
        "contact": "Только отклик/ставка на бирже; прямой контакт недоступен",
        "direct_write": "Нет: ставка/отклик внутри платформы",
        "registration_required": True,
        "registration_note": "Нужна регистрация и отклик; платные отклики/рейтинг",
        "rating_required": True,
        "notes": "Исключён из основного поиска (биржа с конкурсом и рейтингом).",
    },
    "freelancer": {
        "category": CATEGORY_LIMITED,
        "label": "Freelancer.com (биржа фриланса)",
        "contact": "Только bid/contest внутри платформы",
        "direct_write": "Нет: конкурс/ставки, заказчик выбирает исполнителя",
        "registration_required": True,
        "registration_note": "Нужна регистрация и платные/лимитированные bids",
        "rating_required": True,
        "notes": "Исключён из основного поиска (биржа, конкурс, рейтинг).",
    },
    "web_search": {
        "category": CATEGORY_LIMITED,
        "label": "Bing RSS (веб-поиск)",
        "contact": "Зависит от найденной страницы; прямой контакт не гарантирован",
        "direct_write": "Не гарантируется",
        "registration_required": False,
        "registration_note": "Зависит от страницы",
        "rating_required": False,
        "notes": "Экспериментальный; в реальной проверке Bing RSS игнорировал операторы site: и вернул нерелевантные страницы. Выключен и не используется в основном поиске.",
    },
}

DEFAULT_SOURCE_INFO: dict[str, Any] = {
    "category": CATEGORY_DIRECT,
    "label": "Пользовательский источник",
    "contact": "Контакты из текста публикации (Telegram, email, форма, профиль)",
    "direct_write": "Да, при наличии прямого контакта в публикации",
    "registration_required": False,
    "registration_note": "Зависит от публикации",
    "rating_required": False,
    "notes": "",
}


def source_info(key: str) -> dict[str, Any]:
    data = dict(DEFAULT_SOURCE_INFO)
    data.update(SOURCE_POLICY.get(key or "", {}))
    data["key"] = key
    data["category_label"] = CATEGORY_LABELS.get(data["category"], data["category"])
    data["icon"] = CATEGORY_ICONS.get(data["category"], "⚪")
    data["main"] = data["category"] in MAIN_CATEGORIES
    return data


def source_category(key: str) -> str:
    return source_info(key)["category"]


def is_main_source(key: str) -> bool:
    return bool(source_info(key)["main"])


def excluded_source_keys() -> list[str]:
    """Known adapters that must NOT be used in the main search pipeline/lists."""
    return [key for key, info in SOURCE_POLICY.items() if info.get("category") not in MAIN_CATEGORIES]


def main_source_keys() -> list[str]:
    return [key for key, info in SOURCE_POLICY.items() if info.get("category") in MAIN_CATEGORIES]


def source_table() -> list[dict[str, Any]]:
    """Table of all known sources for the UI / docs / diagnostics."""
    rows: list[dict[str, Any]] = []
    for key in SOURCE_POLICY:
        info = source_info(key)
        rows.append({
            "key": key,
            "label": key,
            "name": info["label"],
            "category": info["category"],
            "category_label": info["category_label"],
            "icon": info["icon"],
            "main": info["main"],
            "contact": info["contact"],
            "direct_write": info["direct_write"],
            "registration_required": info["registration_required"],
            "registration_note": info["registration_note"],
            "rating_required": info["rating_required"],
            "notes": info["notes"],
        })
    return rows
