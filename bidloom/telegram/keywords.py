"""Editable Telegram search dictionary: hashtags and phrases (RU + EN, not hardcoded in UI)."""

from __future__ import annotations

import re
from functools import lru_cache

DEFAULT_HASHTAGS: list[tuple[str, str]] = [
    # Russian hashtags (ТЗ + расширение)
    ("#ищу", "ru"), ("#ищуисполнителя", "ru"), ("#ищуразработчика", "ru"),
    ("#нуженразработчик", "ru"), ("#ищупрограммиста", "ru"), ("#заказ", "ru"),
    ("#заказы", "ru"), ("#фриланс", "ru"), ("#разработка", "ru"), ("#сайт", "ru"),
    ("#созданиесайта", "ru"), ("#телеграмбот", "ru"), ("#бот", "ru"),
    ("#автоматизация", "ru"), ("#парсер", "ru"), ("#python", "ru"),
    ("#ищуспециалиста", "ru"), ("#нуженсайт", "ru"), ("#нуженбот", "ru"),
    ("#вебразработка", "ru"), ("#нужнаавтоматизация", "ru"), ("#интернетмагазин", "ru"),
    ("#парсинг", "ru"), ("#нейросеть", "ru"), ("#стартап", "ru"), ("#удаленнаяработа", "ru"),
    ("#заказынаразработку", "ru"), ("#разработкасайтов", "ru"), ("#созданиебота", "ru"),
    ("#нуженпрограммист", "ru"), ("#ищуфрилансера", "ru"),
    # English hashtags
    ("#hiring", "en"), ("#lookingfordeveloper", "en"), ("#needdeveloper", "en"),
    ("#freelance", "en"), ("#webdev", "en"), ("#pythondeveloper", "en"),
    ("#telegrambot", "en"), ("#automation", "en"), ("#parser", "en"), ("#website", "en"),
    ("#ecommerce", "en"), ("#startup", "en"), ("#webdevelopment", "en"), ("#ai", "en"),
    ("#developer", "en"), ("#freelancer", "en"), ("#needadeveloper", "en"),
    ("#project", "en"), ("#paidproject", "en"),
]

DEFAULT_PHRASES: list[tuple[str, str]] = [
    # Russian phrases (ТЗ + расширение)
    ("ищу разработчика", "ru"), ("ищу исполнителя", "ru"), ("ищу программиста", "ru"),
    ("ищу специалиста", "ru"), ("ищу человека для разработки", "ru"), ("ищу человека", "ru"),
    ("ищем разработчика", "ru"), ("ищем исполнителя", "ru"), ("ищем программиста", "ru"),
    ("нужен программист", "ru"), ("нужен разработчик", "ru"), ("нужен специалист", "ru"),
    ("нужен исполнитель", "ru"), ("нужен фрилансер", "ru"), ("нужна команда", "ru"),
    ("ищу подрядчика", "ru"), ("нужен подрядчик", "ru"), ("ищу фрилансера", "ru"),
    ("нужно сделать", "ru"),
    ("нужно сделать сайт", "ru"), ("нужен сайт", "ru"), ("нужен лендинг", "ru"),
    ("нужен телеграм-бот", "ru"), ("нужен telegram-бот", "ru"), ("нужен тг-бот", "ru"),
    ("нужен бот", "ru"), ("нужен парсер", "ru"), ("нужен скрипт", "ru"), ("нужен парсинг", "ru"),
    ("нужна автоматизация", "ru"), ("нужна доработка", "ru"), ("нужна интеграция", "ru"),
    ("нужна нейросеть", "ru"), ("нужен ии-агент", "ru"), ("нужен интернет-магазин", "ru"),
    ("требуется создать интернет-магазин", "ru"), ("требуется разработчик", "ru"),
    ("требуется сайт", "ru"), ("требуется бот", "ru"), ("требуется автоматизация", "ru"),
    ("кто возьмётся за проект", "ru"), ("кто возьмётся", "ru"),
    ("кто может сделать", "ru"), ("кто сможет сделать", "ru"),
    ("есть оплачиваемая задача", "ru"), ("есть оплачиваемая работа", "ru"),
    ("готов заплатить", "ru"), ("готовы заплатить", "ru"), ("готов заплатить за", "ru"),
    ("оплачу работу", "ru"), ("есть бюджет на разработку", "ru"), ("есть бюджет", "ru"),
    ("бюджет на разработку", "ru"), ("сколько будет стоить", "ru"), ("сколько стоит разработка", "ru"),
    ("заказать сайт", "ru"), ("заказать бота", "ru"), ("заказать разработку", "ru"),
    ("разработка телеграм-бота", "ru"), ("разработка сайта", "ru"), ("создание сайта", "ru"),
    ("создание бота", "ru"), ("исправить ошибку", "ru"), ("доработать бота", "ru"),
    ("доработать сайт", "ru"), ("настроить интеграцию", "ru"), ("написать парсер", "ru"),
    ("написать скрипт", "ru"), ("написать бота", "ru"),
    # English phrases
    ("looking for a developer", "en"), ("looking for developer", "en"),
    ("looking for a programmer", "en"), ("looking for a freelancer", "en"),
    ("looking for a web developer", "en"), ("looking for a python developer", "en"),
    ("looking for someone to build", "en"), ("looking for someone to develop", "en"),
    ("need a developer", "en"), ("need a programmer", "en"), ("need a freelancer", "en"),
    ("need a website", "en"), ("need a web developer", "en"), ("need a telegram bot", "en"),
    ("need a bot", "en"), ("need a parser", "en"), ("need a scraper", "en"),
    ("need automation", "en"), ("need an api integration", "en"), ("need an online store", "en"),
    ("need an ecommerce website", "en"), ("need help building", "en"), ("willing to pay", "en"),
    ("paid task", "en"), ("paid project", "en"), ("have a budget", "en"),
    ("budget for development", "en"), ("build an online store", "en"), ("fix a bug", "en"),
    ("fix my website", "en"), ("fix my bot", "en"), ("i want to hire", "en"),
    ("hiring a developer", "en"), ("hiring a freelancer", "en"), ("can someone build", "en"),
    ("can anyone build", "en"), ("who can build", "en"), ("how much would it cost", "en"),
    ("how much to build", "en"), ("need someone to build", "en"), ("need someone to develop", "en"),
    ("need someone to create", "en"), ("need someone to fix", "en"), ("budget available", "en"),
    ("looking to hire", "en"), ("looking to hire a developer", "en"),
]

_HASHTAG_VALUE_RE = re.compile(r"^#[0-9A-Za-z_\u0400-\u04FF]{2,64}$")
_HASHTAG_RE = re.compile(r"^#[A-Za-z_\u0400-\u04FF][\w\u0400-\u04FF]{1,63}$")


class KeywordError(ValueError):
    pass


def normalize_keyword_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower().replace("ё", "е").replace("\u00a0", " ")).strip()


def normalize_hashtag(value: str) -> str:
    raw = (value or "").strip()
    if not raw:
        raise KeywordError("Пустой хэштег.")
    if not raw.startswith("#"):
        raw = "#" + raw
    if not _HASHTAG_RE.fullmatch(raw):
        raise KeywordError("Хэштег должен начинаться с # и содержать буквы/цифры/_, без пробелов (например, #ищу).")
    return raw.lower()


def normalize_phrase(value: str) -> str:
    raw = (value or "").strip().strip(".!?;:,…").strip()
    if "\n" in raw or "\r" in raw:
        raise KeywordError("Фраза не должна содержать перевод строки.")
    norm = normalize_keyword_text(raw)
    if len(norm) < 3:
        raise KeywordError("Слишком короткая фраза (минимум 3 символа).")
    if len(norm) > 120:
        raise KeywordError("Слишком длинная фраза (максимум 120 символов).")
    return norm


def detect_kind(value: str) -> str:
    return "hashtag" if (value or "").strip().startswith("#") else "phrase"


@lru_cache(maxsize=1024)
def _hashtag_pattern(value: str) -> re.Pattern[str]:
    return re.compile(r"(?<![\w#])" + re.escape(value) + r"(?![\w])", re.IGNORECASE | re.UNICODE)


@lru_cache(maxsize=1024)
def _phrase_pattern(value: str) -> re.Pattern[str]:
    # Hyphens and spaces are interchangeable: "telegram-бот" == "telegram бот".
    tokens = [re.escape(tok) for tok in re.split(r"[\s-]+", normalize_keyword_text(value)) if tok]
    body = r"[\s-]+".join(tokens)
    return re.compile(r"(?<!\w)" + body + r"(?!\w)", re.IGNORECASE | re.UNICODE)


def keyword_matches(text: str, keyword: str) -> bool:
    if not text or not keyword:
        return False
    if keyword.startswith("#"):
        return bool(_hashtag_pattern(keyword.lower()).search(text))
    return bool(_phrase_pattern(keyword).search(text))


def match_keywords(text: str, keywords: list[dict]) -> list[str]:
    """Return matched keyword values (enabled keywords only)."""
    if not text or not keywords:
        return []
    hits: list[str] = []
    for kw in keywords:
        if not kw.get("enabled", True):
            continue
        value = str(kw.get("value") or "")
        if value and keyword_matches(text, value):
            hits.append(value)
    return hits
