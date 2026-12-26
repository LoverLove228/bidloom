from __future__ import annotations

import pytest

from bidloom.ai.contacts import extract_contacts
from bidloom.ai.heuristics import analyze_heuristics, extract_budget
from bidloom.models import ServiceCategory, Urgency


def analyze(make_post, text: str, **kwargs):
    post = make_post(text, **kwargs)
    return analyze_heuristics(post, extract_contacts(post))


def test_ru_direct_request_with_budget_and_urgency(make_post):
    a = analyze(make_post, "Ищу исполнителя для разработки Telegram-бота. Бюджет: 45 000 ₽. Срочно, нужно до конца недели. Пишите @buyer_demo")
    assert a.is_commercial_request is True
    assert a.service_category == ServiceCategory.TELEGRAM_BOT
    assert a.budget.stated is True
    assert a.budget.min == 45000 and a.budget.max == 45000
    assert a.budget.currency == "RUB"
    assert a.urgency == Urgency.HIGH
    assert a.feasibility_score >= 0.8
    assert any("прямой запрос исполнителя" in f for f in a.facts)
    assert not any("Потенциальный доход" in f for f in a.facts)
    assert any("Потенциальный доход" in s for s in a.assumptions)


def test_en_direct_request_with_budget(make_post):
    a = analyze(make_post, "Looking for someone to build a Telegram bot for my shop. Willing to pay $500. DM me if you can help.", source="hackernews")
    assert a.is_commercial_request is True
    assert a.language == "en"
    assert a.service_category == ServiceCategory.TELEGRAM_BOT
    assert a.budget.stated is True
    assert (a.budget.min, a.budget.max, a.budget.currency) == (500.0, 500.0, "USD")


def test_contextual_request_without_keywords(make_post):
    a = analyze(
        make_post,
        "У нас интернет-магазин, менеджеры вручную переносят заказы в таблицу. Хотим автоматизировать, чтобы заказы сами падали в Google Sheets. Сколько будет стоить?",
    )
    assert a.is_commercial_request is True
    assert a.service_category in {ServiceCategory.AUTOMATION, ServiceCategory.TABLES}
    assert a.budget.stated is False


def test_recommendation_request_is_commercial(make_post):
    a = analyze(make_post, "Посоветуйте разработчика для интеграции API с нашей CRM.")
    assert a.is_commercial_request is True
    assert a.service_category == ServiceCategory.API


def test_discussion_is_not_commercial(make_post):
    a = analyze(make_post, "What's the best framework for building Telegram bots in 2026? Thoughts?")
    assert a.is_commercial_request is False
    assert a.intent_score < 0.45


def test_seller_posts_are_rejected(make_post):
    ru = analyze(make_post, "Ищу заказы на разработку ботов. Делаю сайты, ботов, скрипты. Портфолио: example.com")
    en = analyze(make_post, "[For Hire] Python developer — automation, bots, scraping. 5 years of experience. Hire me!")
    bait = analyze(make_post, "Нужен разработчик? Я Python-разработчик, готов взять ваш проект под ключ.")
    seeking = analyze(make_post, "SEEKING WORK | Berlin | Remote website fixes | Telegram bots | Rates: starting from $20 | Contact: https://t.me/seller_demo", source="hackernews")
    for a in (ru, en, bait, seeking):
        assert a.is_commercial_request is False
        assert a.intent_score < 0.45
        assert a.feasibility_score <= 0.5


def test_content_marketing_and_market_research_are_not_buyers(make_post):
    samples = [
        "How To Hire Developers For Startups – A Definitive Guide. In the rapidly evolving landscape of technology-driven businesses, hiring skilled developers has become a crucial aspect of launching start-ups.",
        "What skills should I look for when hiring a Salesforce developer in India? When you are looking for someone to work with you should look for people who have a lot of expertise in Apex.",
        "Test willingness to pay with buyer interviews. Unverified: buyers will pay for change data when plain legal search is free. Next: run discovery interviews with willingness-to-pay questions.",
        "Fire load/error only for users willing to pay. A monetization link fetches its wallet address on every page load and fires load or error regardless of the permission state for users willing to pay.",
        "Looking to Hire Freelancer a PHPRunner Web Developer. I came across Paperub, where businesses can Hire Freelancer. Has anyone hired a PHPRunner developer through Paperub? Read More: https://paperub.example",
    ]
    for text in samples:
        a = analyze(make_post, text, source="github")
        assert a.is_commercial_request is False, text[:80]


def test_willing_to_pay_variants(make_post):
    buyer = analyze(make_post, "Willing to pay $500 for a Telegram bot for my shop. Need a bot that accepts orders and sends them to Google Sheets.", source="hackernews")
    assert buyer.is_commercial_request is True
    commenter = analyze(make_post, "Users willing to pay for a faster checkout flow are the only ones we should interview for pricing.", source="hackernews")
    assert commenter.is_commercial_request is False


def test_unpaid_and_prohibited_requests_are_not_commercial(make_post):
    unpaid = analyze(make_post, "Бесплатно нужен сайт для некоммерческого проекта, кто может помочь?")
    assert unpaid.is_commercial_request is False
    assert any("неоплачиваемой" in f for f in unpaid.red_flags)
    assert unpaid.feasibility_score <= 0.45

    reviews = analyze(make_post, "Написать три отзыва (Бюджет: 150 ₽, для всех). Оставить отличный отзыв на магазин.", is_order_listing=True)
    assert reviews.is_commercial_request is False
    assert reviews.feasibility_score <= 0.1

    bypass = analyze(make_post, "Нужен скрипт для обхода капчи и массовой регистрации аккаунтов. Бюджет 20 000 ₽.")
    assert bypass.is_commercial_request is False
    assert bypass.feasibility_score <= 0.1

    farm = analyze(make_post, "Хочу бота тг фармы вертов", is_order_listing=True)
    assert farm.is_commercial_request is False


def test_non_it_marketplace_orders_get_low_fit(make_post):
    seo = analyze(make_post, "Семантическое ядро для расширения сайта - 900UAH. Нужно собрать и кластеризовать семантическое ядро для сайта.", is_order_listing=True)
    assert seo.is_commercial_request is True  # it is a real order on a marketplace...
    assert seo.feasibility_score < 0.2  # ...but not a development task
    assert seo.service_category == ServiceCategory.NONE

    design = analyze(make_post, "Простой дизайн-проект помещения для ТЦ (25кв.м). Нужно сделать дизайн-проект помещения: 3D визуализация, обмерный план, PDF.", is_order_listing=True)
    assert design.feasibility_score < 0.2

    promo = analyze(make_post, "Помощь в продвижении продукта (Бюджет: 3 000 ₽, для всех). Нужно привести клиентов на создание сайта, плачу за каждую закрытую сделку.", is_order_listing=True)
    assert promo.feasibility_score < 0.2

    infographic = analyze(make_post, "Инфографика для маркетплейсов (Бюджет: 5 000 ₽). Нужно разработать дизайн и 20+ карточек из 5 слайдов для WB, Ozon и ЯМ. ИИшные карточки не подойдут.", is_order_listing=True)
    assert infographic.feasibility_score < 0.2

    channel = analyze(make_post, "Наполнение контентом и целевое продвижение Telegram-канала — Южная Корея. Необходимо выполнить комплекс работ по первичному наполнению и продвижению нового информационного Telegram-канала. Также реализован Telegram-бот.", is_order_listing=True)
    assert channel.feasibility_score < 0.2

    design_journal = analyze(make_post, "Ищем опытного дизайнера-верстальщика. Нужна профессиональная верстка журнала с учетом современных тенденций редакционного дизайна, работа с текстами и фотографиями.", is_order_listing=True)
    assert design_journal.feasibility_score < 0.2

    engineering = analyze(make_post, "Раздел ПЗУ п. Запрудня, ул. Карла Маркса, д. 9. Требования к составу проектной документации: ситуационный план, схема демонтажных работ, генплан, наружные сети водоснабжения.", is_order_listing=True)
    assert engineering.feasibility_score < 0.2


def test_dev_tasks_are_not_overridden_by_incidental_words(make_post):
    layout = analyze(make_post, "Вёрстка и наполнение внутренних страниц сайта на WordPress на украинском и русском языках. Нужно сверстать внутренние страницы и наполнить их контентом.", is_order_listing=True)
    assert layout.feasibility_score >= 0.5
    assert layout.service_category == ServiceCategory.WEB

    bot = analyze(make_post, "Разработка Telegram-бота для рекламы и продвижения магазина. Нужен бот, который делает рассылку акций и собирает заказы.", is_order_listing=True)
    assert bot.feasibility_score >= 0.55
    assert bot.service_category == ServiceCategory.TELEGRAM_BOT

    mobile = analyze(make_post, "Создание мобильного приложения для книжного магазина с интеграцией WooCommerce. Ищу разработчика для создания мобильного приложения для Android и iOS.", is_order_listing=True)
    assert 0.35 <= mobile.feasibility_score <= 0.55

    hardware = analyze(make_post, "Разработка и сборка нагрудного датчика дыхания под ключ (ESP32 / Arduino IDE + Wi-Fi веб-интерфейс).", is_order_listing=True)
    assert hardware.feasibility_score <= 0.35


def test_bounty_lean_is_commercial_but_low_fit(make_post):
    a = analyze(make_post, "bounty: ANONYMOUS_STAND_IN prefix stripping in nbe_bridge::lean_name. Lean 4 theorem prover soundness bug. Still present on main. Reproducer boom.lean. Funding available for the fix.", source="github")
    assert a.is_commercial_request is True
    assert a.feasibility_score <= 0.3


def test_no_budget_is_never_invented(make_post):
    a = analyze(make_post, "Нужен Telegram-бот для магазина. Кто может сделать?")
    assert a.is_commercial_request is True
    assert a.budget.stated is False
    assert a.budget.min is None and a.budget.max is None and a.estimated_revenue is not None
    assert a.estimated_revenue.min is not None
    assert "предположение" in a.estimated_revenue.rationale.lower() or "вилка" in a.estimated_revenue.rationale.lower()


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Бюджет: 45 000 ₽", (45000.0, 45000.0, "RUB")),
        ("Бюджет: 600  ₽, для всех", (600.0, 600.0, "RUB")),
        ("Нужна программа для бизнеса. Бюджет до 50к. Кто может сделать?", (None, 50000.0, "RUB")),
        ("Ищу разработчика. Бюджет от 10 000 до 20 000 руб. Нужно автоматизировать отчеты.", (10000.0, 20000.0, "RUB")),
        ("Готов заплатить 30 000 рублей за бота.", (30000.0, 30000.0, "RUB")),
        ("Willing to pay $500 for a bot.", (500.0, 500.0, "USD")),
        ("Budget is around $1,500 for the MVP.", (1500.0, 1500.0, "USD")),
        ("Our budget is up to 5000 USD for this integration.", (None, 5000.0, "USD")),
        ("Инженер Python - 2500EUR", (2500.0, 2500.0, "EUR")),
        ("Продвижение сайта - 2080PLN", (2080.0, 2080.0, "PLN")),
    ],
)
def test_budget_extraction_variants(text, expected):
    listing = "2500EUR" in text or "2080PLN" in text  # marketplace title format "- 2500EUR"
    result = extract_budget(text, "ru", is_order_listing=listing)
    b = result.budget
    assert b.stated is True
    assert (b.min, b.max, b.currency) == expected


def test_budget_extraction_ignores_non_budget_numbers():
    result = extract_budget("За 5 лет опыта я заработал 100 000 рублей на фрилансе. Готов обсудить проект.", "ru")
    assert result.budget.stated is False


def test_budget_extraction_for_listing_code_without_currency_word():
    result = extract_budget("Получение данных об активности - 700UAH", "ru", is_order_listing=True)
    assert result.budget.stated is True
    assert (result.budget.min, result.budget.currency) == (700.0, "UAH")
    # Without budget context and without listing status the same code is not a stated budget.
    generic = extract_budget("Я потратил 700UAH на рекламу и хочу автоматизировать отчёты.", "ru")
    assert generic.budget.stated is False


def test_urgency_not_urgent(make_post):
    a = analyze(make_post, "Нужен Telegram-бот для магазина. Не срочно, бюджет 30 000 ₽. Кто может сделать?")
    assert a.urgency in {Urgency.LOW, Urgency.UNKNOWN}
    assert a.urgency != Urgency.HIGH


def test_currency_assumption_is_marked(make_post):
    a = analyze(make_post, "Нужен Telegram-бот. Бюджет 30000. Кто может сделать?")
    assert a.budget.stated is True
    assert a.budget.currency == "RUB"
    assert any("Валюта бюджета не указана" in s for s in a.assumptions)
    assert any("валюта в тексте не указана" in f for f in a.facts)
