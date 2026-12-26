"""Optional browser smoke tests for the Streamlit UI.

Skipped by default. To run against a live app:
    $env:BIDLOOM_UI_URL="http://localhost:8501"
    $env:CHROME_PATH="C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe"   # optional
    python -m pytest tests/test_ui_smoke.py -q

Requires `playwright` (requirements-dev.txt) and installed Chrome/Chromium/Edge.
The tests only use safe, reversible actions (favorite toggle, filter reset,
hidden-lead restore) so they can run on the real database.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

UI_URL = os.environ.get("BIDLOOM_UI_URL", "").strip()
if not UI_URL:
    pytest.skip("BIDLOOM_UI_URL не задан — браузерный smoke-тест пропущен (требует запущенный Streamlit).", allow_module_level=True)

sync_api = pytest.importorskip("playwright.sync_api", reason="playwright не установлен")
sync_playwright = sync_api.sync_playwright

SECTIONS = [
    ("Главная панель", "Главная панель"),
    ("Лучшие прямые заказы", "Лучшие прямые заказы"),
    ("Новые заказы сегодня", "Новые заказы сегодня"),
    ("Заказы с бюджетом", "Заказы с бюджетом"),
    ("Telegram-заказы", "Telegram-заказы"),
    ("Русскоязычные", "Русскоязычные"),
    ("Англоязычные", "Англоязычные"),
    ("Заказы в рублях", "Заказы в рублях"),
    ("В долларах", "В долларах"),
    ("Без указанного бюджета", "Без указанного бюджета"),
    ("Избранное", "Избранное"),
    ("История", "История"),
    ("Нет прямого контакта", "Нет прямого контакта"),
    ("Старые публикации", "Старые публикации"),
    ("Диагностика источников", "Диагностика источников"),
    ("Статистика", "Статистика"),
    ("Telegram-источники", "Telegram-источники"),
    ("Все найденные лиды", "Все найденные лиды"),
    ("Лучшие лиды", "Лучшие лиды"),
    ("Другие источники", "Другие источники"),
    ("Поиск", "Поиск"),
    ("Фильтры", "Фильтры"),
    ("AI-ответы", "AI-ответы"),
    ("Настройки источников", "Настройки источников"),
    ("Настройки AI", "Настройки AI"),
    ("Журнал ошибок", "Журнал ошибок"),
    ("Управление БД", "Управление БД"),
]


def _chrome_path() -> str | None:
    env = os.environ.get("CHROME_PATH")
    if env and Path(env).exists():
        return env
    for candidate in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        "/usr/bin/chromium", "/usr/bin/chromium-browser", "/usr/bin/google-chrome",
    ):
        if Path(candidate).exists():
            return candidate
    return None


@pytest.fixture(scope="module")
def page():
    with sync_playwright() as p:
        launch_kwargs = {"headless": True}
        chrome = _chrome_path()
        if chrome:
            launch_kwargs["executable_path"] = chrome
        browser = p.chromium.launch(**launch_kwargs)
        pg = browser.new_page(viewport={"width": 1500, "height": 1000})
        pg.goto(UI_URL, wait_until="domcontentloaded", timeout=60000)
        pg.wait_for_selector(".lh-hero", timeout=40000)
        pg.wait_for_timeout(2500)
        yield pg
        browser.close()


def _wait_text(page, text: str, timeout: int = 10000) -> None:
    page.wait_for_function("(t) => document.body.innerText.includes(t)", arg=text, timeout=timeout)


def _nav(page, label: str, expected_heading: str | None = None) -> None:
    page.locator("section[data-testid='stSidebar'] label").filter(has_text=label).first.click()
    page.wait_for_timeout(1000)
    if expected_heading:
        page.wait_for_function(
            "(h) => { const el = document.querySelector('.lh-section-head h2'); return !!(el && el.innerText.includes(h)); }",
            arg=expected_heading, timeout=15000,
        )
        page.wait_for_timeout(500)
    else:
        page.wait_for_timeout(1000)


def test_all_sections_render_without_exceptions(page):
    for click_label, heading in SECTIONS:
        _nav(page, click_label, expected_heading=heading)
        assert page.locator('[data-testid="stException"]').count() == 0, f"Исключение в разделе {click_label}"
        text = page.locator(".lh-section-head h2").first.inner_text()
        assert heading in text, (click_label, text)


def test_telegram_sources_subpages_render(page):
    _nav(page, "Telegram-источники", expected_heading="Telegram-источники")
    subpages = [
        ("Подключение Telegram", "Подключение официального Telegram API"),
        ("Словарь поиска", "Словарь поиска: хэштеги и фразы"),
        ("Настройки поиска", "Настройки поиска и мониторинга Telegram"),
        ("Найти новые источники", "Поиск новых публичных источников"),
        ("Источники и мониторинг", "Мониторинг новых сообщений"),
    ]
    for label, marker in subpages:
        page.locator('[role="radio"]').filter(has_text=label).first.click()
        page.wait_for_timeout(1200)
        _wait_text(page, marker)
        assert page.locator('[data-testid="stException"]').count() == 0, f"Исключение в подразделе {label}"


def test_filters_favorite_hide_and_restore(page):
    _nav(page, "Фильтры", "Фильтры")
    page.get_by_role("button", name="🔥 Горячие ≥75").click()
    _wait_text(page, "Найдено:")
    page.get_by_role("button", name="♻️ Сбросить фильтры").first.click()
    _wait_text(page, "Фильтры сброшены")

    _nav(page, "Все найденные лиды", "Все найденные лиды")
    cards = page.locator("div[data-testid='stLayoutWrapper'] > div[data-testid='stVerticalBlock']")
    if cards.count() == 0:
        pytest.skip("В базе нет публикаций для проверки действий с лидом")
    first = cards.first
    first.get_by_role("button", name="☆ В избранное").click()
    _wait_text(page, "Добавлено в избранное")
    cards.first.get_by_role("button", name="⭐ Убрать из избранного").click()
    _wait_text(page, "Удалено из избранного")

    cards.first.get_by_role("button", name="🙈 Скрыть лид").click()
    _wait_text(page, "Лид скрыт")
    _nav(page, "Фильтры", "Фильтры")
    page.get_by_role("checkbox", name="Показывать скрытые лиды").check(force=True)
    page.wait_for_timeout(1800)
    restore = page.get_by_role("button", name="↩️ Вернуть из скрытых")
    assert restore.count() >= 1
    restore.first.evaluate("el => el.click()")
    _wait_text(page, "возвращён в новые")
    assert page.locator('[data-testid="stException"]').count() == 0


# Hard v5: main UI surfaces must never show exchanges, UAH or other currencies.
FORBIDDEN_UI_MARKERS = (
    "FL.ru", "Freelancehunt", "Freelancer.com", "UAH", "грн", "₴",
    "fl_ru", "freelancehunt", "web_search",
)
STRICT_SECTIONS = [
    ("Лучшие прямые заказы", "Лучшие прямые заказы"),
    ("Все найденные лиды", "Все найденные лиды"),
    ("Лучшие лиды", "Лучшие лиды"),
    ("Другие источники", "Другие источники"),
    ("Поиск", "Поиск"),
    ("Фильтры", "Фильтры"),
    ("Статистика", "Статистика"),
    ("Диагностика источников", "Диагностика источников"),
    ("Настройки источников", "Настройки источников"),
    ("Нет прямого контакта", "Нет прямого контакта"),
]


def test_no_exchanges_or_foreign_currency_in_main_ui(page):
    for click_label, heading in STRICT_SECTIONS:
        _nav(page, click_label, expected_heading=heading)
        text = page.locator("body").inner_text()
        for marker in FORBIDDEN_UI_MARKERS:
            assert marker not in text, f"{marker!r} найден в разделе {click_label}"
        assert page.locator('[data-testid="stException"]').count() == 0, click_label
