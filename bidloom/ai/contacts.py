"""Public contact extraction.

Only data already visible in the publication or its public author profile is
used. Phone numbers, private invites and hidden personal data are never parsed.
"""

from __future__ import annotations

import re

from ..models import ContactInfo, ContactMethod, RawPost
from ..utils import normalize_text

_TELEGRAM_RESERVED = {
    "joinchat", "share", "proxy", "socks", "addstickers", "addlist", "addemoji",
    "addtheme", "setlanguage", "confirmphone", "login", "invoice", "boost", "contact",
    "iv", "bg", "c", "s", "channel", "botfather", "spambot", "username", "user",
    "giftcode", "m", "a", "z", "dl", "add", "socks5",
}

_USERNAME_RE = re.compile(r"(?<![\w@/])@([A-Za-z][A-Za-z0-9_]{4,31})\b")
_TME_RE = re.compile(
    r"(?:https?://)?(?:t\.me|telegram\.me)/([A-Za-z][A-Za-z0-9_]{3,31})(?:[/?#][^\s<>\"')\]]*)?",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"(?<![\w.+-])([A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)\b")
_BAD_TLDS = {"png", "jpg", "jpeg", "gif", "webp", "svg", "js", "css", "py", "md"}
_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+", re.IGNORECASE)
_FORM_HOSTS = (
    "forms.gle", "docs.google.com/forms", "forms.yandex", "tally.so", "typeform.com",
    "jotform.com", "forms.office.com", "airtable.com/shr", "notion.so/form", "forms.clickup",
    "forms.zohopublic", "surveymonkey.com", "forms.app", "formsite.com",
)
_FORM_CONTEXT_RE = re.compile(
    r"(?:форма\s+связи|форма\s+заявки|заполнить\s+форму|оставить\s+заявку|contact\s+form|brief\s+form|intake\s+form|form\s*:|анкета|заявка)\s*[:\-—]?\s*$",
    re.IGNORECASE,
)


def _valid_email(email: str) -> bool:
    local, _, domain = email.partition("@")
    tld = domain.rsplit(".", 1)[-1].lower()
    if tld in _BAD_TLDS or len(tld) < 2:
        return False
    if local.lower() in {"example", "test", "noreply", "no-reply", "mailer-daemon"}:
        return False
    if domain.lower() in {"example.com", "example.org", "domain.com", "email.com"}:
        return False
    return True


def extract_contacts(post: RawPost) -> ContactInfo:
    text = normalize_text(post.full_text)
    # Strip code-ish URLs to reduce false positives? Telegram links are useful, keep them.
    methods: list[ContactMethod] = []
    seen: set[tuple[str, str]] = set()

    def add(method: ContactMethod) -> None:
        key = (method.kind, method.value.lower())
        if key not in seen:
            seen.add(key)
            methods.append(method)

    usernames: list[str] = []
    for m in _TME_RE.finditer(text):
        name = m.group(1)
        if name.lower() in _TELEGRAM_RESERVED or name.startswith("+"):
            continue
        # t.me/s/channel and t.me/c/... are not direct user contacts.
        full_match = m.group(0).lower()
        if "/s/" in full_match or "/c/" in full_match or "joinchat" in full_match:
            continue
        if name not in usernames:
            usernames.append(name)
    for m in _USERNAME_RE.finditer(text):
        name = m.group(1)
        if name.lower() in _TELEGRAM_RESERVED:
            continue
        if name not in usernames:
            usernames.append(name)

    for name in usernames:
        add(
            ContactMethod(
                kind="telegram",
                label=f"Telegram: @{name}",
                value=f"@{name}",
                url=f"https://t.me/{name}",
                is_public=True,
                origin="post",
            )
        )

    for m in _EMAIL_RE.finditer(text):
        email = m.group(1).rstrip(".")
        if not _valid_email(email):
            continue
        add(
            ContactMethod(
                kind="email",
                label=f"Email: {email}",
                value=email,
                url=f"mailto:{email}",
                is_public=True,
                origin="post",
            )
        )

    # Public contact forms explicitly linked in the post (Google Forms, Tally, Typeform…).
    for m in _URL_RE.finditer(text):
        url = m.group(0).rstrip(".,;:!?)")
        low = url.lower()
        before = text[max(0, m.start() - 70) : m.start()]
        is_form = any(host in low for host in _FORM_HOSTS) or bool(_FORM_CONTEXT_RE.search(before))
        if not is_form:
            continue
        add(
            ContactMethod(
                kind="form",
                label=f"Форма связи: {url}",
                value=url,
                url=url,
                is_public=True,
                origin="post",
            )
        )

    author_username = (post.author_username or "").strip().lstrip("@")
    author_name = (post.author_name or "").strip() or None
    author_url = (post.author_url or "").strip() or None
    if author_name and author_name.lower() in {"[deleted]", "deleted", "automoderator", "automoderator"}:
        author_name = None
        author_username = ""
        author_url = None
    if author_username and author_username.lower() in {"[deleted]", "deleted", "automoderator"}:
        author_username = ""
        author_url = None

    # Profile links are exposed for the UI, but a profile counts as a direct
    # contact method only where the platform really allows private messages to
    # the author (Telegram user in a public group, Reddit user profile).
    if author_username and post.source == "telegram":
        add(
            ContactMethod(
                kind="profile",
                label=f"Публичный Telegram автора: @{author_username}",
                value=f"@{author_username}",
                url=author_url or f"https://t.me/{author_username}",
                is_public=True,
                origin="profile",
            )
        )
    elif author_username and post.source == "reddit":
        add(
            ContactMethod(
                kind="profile",
                label=f"Публичный профиль Reddit: u/{author_username}",
                value=author_username,
                url=author_url or f"https://www.reddit.com/user/{author_username}",
                is_public=True,
                origin="profile",
            )
        )

    reply_url = post.url
    raw = post.raw or {}
    chat_kind = str(raw.get("chat_kind") or "").lower()
    # A Telegram broadcast channel post does NOT give a direct line to the
    # author; only group messages (where a reply reaches the author) count,
    # unless an explicit @username/email is found above.
    telegram_reply_ok = post.source == "telegram" and (
        chat_kind in {"group", "supergroup", "chat"}
        or bool(raw.get("reply_possible"))
        or bool(raw.get("can_reply"))
    )
    reply_possible = telegram_reply_ok or post.source in {"reddit", "hackernews", "github"}
    reply_labels = {
        "fl_ru": "Отклик на заказ на FL.ru (биржа, контакт ограничен)",
        "freelancehunt": "Отклик на заказ на Freelancehunt (биржа, контакт ограничен)",
        "freelancer": "Отклик на заказ на Freelancer.com (биржа, контакт ограничен)",
        "reddit": "Ответить автору в обсуждении Reddit",
        "github": "Ответить автору в issue на GitHub",
        "hackernews": "Ответить автору в обсуждении Hacker News",
        "telegram": (
            "Ответить автору в Telegram (сообщение в группе)"
            if telegram_reply_ok
            else "Открыть публикацию в Telegram (прямой контакт не гарантирован)"
        ),
    }
    add(
        ContactMethod(
            kind="reply",
            label=reply_labels.get(post.source, "Открыть публикацию (ответ не гарантирован)"),
            value=reply_url,
            url=reply_url,
            is_public=True,
            origin="platform",
        )
    )

    order = {"telegram": 0, "email": 1, "form": 2, "profile": 3, "reply": 4, "website": 5}
    methods.sort(key=lambda m: order.get(m.kind, 9))
    primary = methods[0]
    primary_label = primary.label
    if primary.kind == "telegram":
        primary_label = f"Написать в Telegram: {primary.value}"
    elif primary.kind == "email":
        primary_label = f"Написать на email: {primary.value}"
    elif primary.kind == "form":
        primary_label = f"Заполнить форму связи: {primary.url or primary.value}"
    elif primary.kind == "profile":
        primary_label = f"Написать автору: {primary.label}"
    elif primary.kind == "reply":
        if reply_possible:
            primary_label = primary.label
        else:
            primary_label = "Прямой контакт не указан — открыть публикацию"

    first_username = usernames[0] if usernames else (author_username or None)
    return ContactInfo(
        author_name=author_name,
        username=first_username,
        profile_url=author_url or (f"https://t.me/{author_username}" if author_username and post.source == "telegram" else None),
        primary_method=primary_label,
        reply_url=reply_url,
        reply_possible=reply_possible,
        methods=methods,
    )
