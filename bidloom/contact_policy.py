"""Strict direct-contact policy (v4).

Priority of contact methods:
  1. Public Telegram username of the author (group sender / explicit @username)
  2. Reply to the author in Telegram (message/comments)
  3. Public email
  4. Public profile with personal message / contact possibility
  5. Public contact form
  6. Reply directly under the publication (only for sources where replies are
     real and open: Telegram, Reddit, Hacker News, GitHub)

Marketplaces with bids/ratings (FL.ru, Freelancehunt, Freelancer.com) never
count as direct contact. Leads without a real way to contact the author go to
the separate "Нет прямого контакта" section and are excluded from main lists.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .models import ContactInfo
from .source_policy import is_main_source, source_info

# Sources where a public reply in the thread is a real, open way to contact
# the author. Telegram is handled separately: only public group messages (or a
# reply-able author) count; a broadcast channel post is NOT direct contact.
REPLY_DIRECT_SOURCES = {"reddit", "hackernews", "github"}


@dataclass
class ContactAccess:
    priority: int = 0
    method: str = "Контакт не найден"
    direct_contact: bool = False
    can_write_directly: str = "Нет"
    registration_required: bool = False
    registration_note: str = ""
    rating_required: bool = False
    platform_limited: bool = False
    source_category: str = "direct_no_rating"
    source_category_label: str = "Прямой контакт без рейтинга"
    source_contact_note: str = ""
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_contact(source: str, contact: ContactInfo) -> ContactAccess:
    info = source_info(source)
    limited = (not info["main"]) or info["category"] == "limited_contact"
    kinds = [m.kind for m in contact.methods]
    kind_set = set(kinds)
    priority = 0
    method = "Контакт не найден"
    if not limited:
        if source == "telegram" and "profile" in kind_set:
            priority, method = 1, "Публичный Telegram username автора"
        elif "telegram" in kind_set:
            priority, method = 1, "Публичный Telegram username"
        elif source == "telegram" and "reply" in kind_set and contact.reply_possible:
            priority, method = 2, "Ответить автору в Telegram (сообщение/группа)"
        elif "email" in kind_set:
            priority, method = 3, "Публичный email"
        elif "profile" in kind_set:
            priority, method = 4, "Публичный профиль с возможностью написать"
        elif "form" in kind_set:
            priority, method = 5, "Публичная форма связи"
        elif "reply" in kind_set:
            if source in REPLY_DIRECT_SOURCES:
                priority, method = 6, "Можно оставить ответ под объявлением"
            else:
                # e.g. a Telegram broadcast-channel post without @username/email:
                # opening the post is not a confirmed way to reach the author.
                priority, method = 0, "Прямой контакт не указан"
    else:
        priority, method = 0, "Контакт ограничен платформой (биржа/отклики)"

    reply_real = priority in (1, 2, 3, 4, 5) or (priority == 6 and source in REPLY_DIRECT_SOURCES)
    direct = bool(not limited and reply_real)

    if limited:
        can_write = "Нет: площадка требует отклик/ставку или рейтинг"
    elif priority == 1:
        can_write = "Да, написать напрямую в Telegram"
    elif priority == 2:
        can_write = "Да, ответить автору в Telegram"
    elif priority in (3, 4, 5):
        can_write = "Да, напрямую"
    elif priority == 6 and source in REPLY_DIRECT_SOURCES:
        can_write = "Через ответ под публикацией"
    else:
        can_write = "Нет: прямой контакт не найден"

    if limited:
        note = info["notes"] or "Площадка исключена из основного поиска (конкуренция/рейтинг)."
    elif direct:
        note = f"Способ связи: {method}. Рейтинг и отзывы не требуются."
    else:
        note = "Публикация не содержит подтверждённого способа связаться с автором."
    return ContactAccess(
        priority=priority,
        method=method,
        direct_contact=direct,
        can_write_directly=can_write,
        registration_required=bool(info.get("registration_required", False)),
        registration_note=str(info.get("registration_note") or ""),
        rating_required=bool(info.get("rating_required", False)),
        platform_limited=bool(limited),
        source_category=str(info["category"]),
        source_category_label=str(info["category_label"]),
        source_contact_note=str(info.get("contact") or ""),
        note=note,
    )


def contact_is_direct(source: str, contact: ContactInfo) -> bool:
    return evaluate_contact(source, contact).direct_contact
