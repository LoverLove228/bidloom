# -*- coding: utf-8 -*-
"""Tests for v4: RU/EN only, RUB/USD only, direct contact only, sections, migration."""

from __future__ import annotations

from datetime import timedelta

from bidloom.ai.contacts import extract_contacts
from bidloom.ai.heuristics import analyze_heuristics
from bidloom.ai.scorer import WEIGHTS, score_lead
from bidloom.contact_policy import REPLY_DIRECT_SOURCES, evaluate_contact
from bidloom.db import Database
from bidloom.models import (
    ContactInfo,
    ContactMethod,
    ContactStatus,
    LeadFilters,
    LeadStatus,
    RawPost,
)
from bidloom.source_policy import (
    CATEGORY_DIRECT,
    CATEGORY_DIRECT_REG,
    CATEGORY_LIMITED,
)
from bidloom.sources.registry import build_enabled_adapters
from bidloom.utils import budget_to_rub, detect_language, is_supported_currency, utcnow

TG = dict(source="telegram", source_label="Telegram")
REDDIT = dict(source="reddit", source_label="Reddit")
HN = dict(source="hackernews", source_label="Hacker News")

HOT_GROUP = (
    "Ищу исполнителя для разработки Telegram-бота с оплатой. Бюджет: 60 000 ₽. "
    "Срочно, сегодня! Нужно принимать заказы и отправлять их в Google Sheets. Пишите в личку."
)
HOT_CHANNEL = (
    "Ищу исполнителя для разработки Telegram-бота с оплатой. Бюджет: 60 000 ₽. "
    "Срочно, сегодня! Нужно принимать заказы и отправлять их в Google Sheets."
)
HOT_REDDIT = (
    "Looking for a Python developer to build a web scraper with a dashboard. "
    "Budget $400. Reply here or DM me."
)
NO_BUDGET = "Ищу разработчика для автоматизации отчётов в Google Sheets на Python. Срочно! Пишите в личку."
EUR_ORDER = "Ищу разработчика для сайта на WordPress. Бюджет 500 €. Пишите @buyer_eur"
OLD_ORDER = "Нужен парсер товаров на Python. Бюджет 70 000 ₽. Кто может сделать? Пишите в личку."
FL_ORDER = "Нужен парсер товаров на Python. Бюджет 25 000 ₽. Кто может сделать? Пишите @buyer_demo"
DISCUSSION = "What is the best Telegram bot framework in 2026? Thoughts?"
SELLER = "Ищу заказы на разработку ботов. Делаю сайты, ботов, скрипты. Портфолио: example.com"


def add_lead(repo, make_post, text, *, published_at=None, **kwargs):
    post = make_post(text, published_at=published_at or utcnow(), **kwargs)
    post_id, created = repo.insert_post(post)
    assert created
    contact = extract_contacts(post)
    analysis = analyze_heuristics(post, contact)
    breakdown = score_lead(post, analysis, contact)
    lead_id = repo.save_lead(post_id, analysis, breakdown, contact)
    repo.mark_post_processed(post_id)
    return lead_id, post, analysis, contact, breakdown


# ---------------------------------------------------------------------------
# 1. Language policy: RU/EN only, everything else -> "other"
# ---------------------------------------------------------------------------


def test_language_detection_ru_en_other():
    assert detect_language("Ищу исполнителя для разработки Telegram-бота. Бюджет 60 000 ₽.") == "ru"
    assert detect_language("Looking for a Python developer to build a scraper. Budget $400.") == "en"
    # Russian text with a foreign currency is still Russian.
    assert detect_language("Ищу разработчика в Украине. Бюджет 1000 грн.") == "ru"
    assert detect_language("Семантическое ядро для расширения сайта - 900UAH. Нужно собрать и кластеризовать семантическое ядро для сайта.") == "ru"
    assert detect_language("Ищу разработчика для сайта. Бюджет 100000 тенге.") == "ru"
    # Other Cyrillic languages are not Russian.
    assert detect_language("Потрібен розробник для створення сайту. Бюджет 1000 грн.") == "other"
    assert detect_language("Търся разработчик за сайт. Бюджет 500 лв.") == "other"
    assert detect_language("Патрэбен распрацоўшчык для сайта. Бюджэт 500 долараў.") == "other"
    assert detect_language("Потребан програмер за израду сајта. Буџет 500 евра.") == "other"
    assert detect_language("Сайт жасау үшін бағдарламашы керек. Бюджет 50000 теңге.") == "other"
    # Other Latin-script languages are not English.
    assert detect_language("Szukam programisty do zbudowania strony. Budżet 5000 zł.") == "other"
    assert detect_language("Ich suche einen Entwickler für eine Webseite. Budget 500 Euro.") == "other"
    assert detect_language("Je cherche un développeur pour créer un site web. Budget 500 euros.") == "other"
    assert detect_language("Busco un desarrollador para crear una página web. Presupuesto 500 euros.") == "other"
    assert detect_language("") == "other"


def test_language_filter_excludes_other_from_main_views(repo, make_post):
    now = utcnow()
    ru_id, *_ = add_lead(
        repo, make_post, HOT_GROUP, published_at=now - timedelta(hours=1),
        raw={"chat_kind": "group"}, author_username="buyer_group", **TG,
    )
    other_id, *_ = add_lead(
        repo, make_post, DISCUSSION, published_at=now - timedelta(hours=1), **HN,
    )
    # A commercial order whose content was detected as "other": simulate the
    # content-based language result of a non-RU/EN publication.
    with repo.connect() as conn:
        conn.execute("UPDATE leads SET language = 'other' WHERE id = ?", (other_id,))
        conn.execute("UPDATE posts SET detected_language = 'other' WHERE external_id = (SELECT external_id FROM posts WHERE id = (SELECT post_id FROM leads WHERE id = ?))", (other_id,))

    main_ids = {c.id for c in repo.query_view("all", min_show=0, best_min=0)}
    assert main_ids == {ru_id}
    assert other_id not in {c.id for c in repo.query_view("best_direct", min_show=0, best_min=0)}
    assert other_id not in {c.id for c in repo.query_view("en", min_show=0, best_min=0)}
    assert other_id not in {c.id for c in repo.query_view("ru", min_show=0, best_min=0)}

    # Hard v5: legacy bypass flags are ignored; other languages never leak into search.
    f = LeadFilters(only_ru_en=False, contact_group="all", include_noncommercial=True, fresh_days=None)
    assert other_id not in {c.id for c in repo.search_leads(f)}


# ---------------------------------------------------------------------------
# 2. Currency policy: RUB and USD only, never convert other currencies
# ---------------------------------------------------------------------------


def test_currency_policy_only_rub_usd():
    assert is_supported_currency("RUB") and is_supported_currency("USD")
    assert is_supported_currency("rub") and is_supported_currency("usd")
    for code in ("EUR", "GBP", "UAH", "KZT", "BYN", "PLN", "TRY", ""):
        assert not is_supported_currency(code), code
    assert budget_to_rub(1000, 2000, "RUB") == 2000.0
    assert budget_to_rub(1000, 2000, "RUB") == 2000.0
    # No cross-currency conversion.
    assert budget_to_rub(500, 500, "USD") is None
    assert budget_to_rub(500, 500, "EUR") is None
    assert budget_to_rub(900, 900, "UAH") is None
    assert budget_to_rub(900, 900, None) is None


def test_unsupported_currency_excluded_from_main_views_and_scores_zero_budget(repo, make_post):
    now = utcnow()
    rub_id, _rp, _ra, _rc, rub_b = add_lead(
        repo, make_post, HOT_GROUP, published_at=now - timedelta(hours=1),
        raw={"chat_kind": "group"}, author_username="buyer_group", **TG,
    )
    eur_id, _ep, eur_a, _ec, eur_b = add_lead(
        repo, make_post, EUR_ORDER, published_at=now - timedelta(hours=1),
        raw={"chat_kind": "group"}, author_username="buyer_eur", **TG,
    )
    assert eur_a.budget.stated and eur_a.budget.currency == "EUR"
    assert eur_b.budget == 0.0  # unsupported currency gets no budget points
    assert rub_b.budget == WEIGHTS["budget"]

    main_ids = {c.id for c in repo.query_view("all", min_show=0, best_min=0)}
    assert rub_id in main_ids and eur_id not in main_ids
    for view in ("best_direct", "today", "budget", "budget_rub", "budget_usd", "ru", "telegram"):
        assert eur_id not in {c.id for c in repo.query_view(view, min_show=0, best_min=0)}, view

    eur_card = repo.get_lead(eur_id)
    assert eur_card.budget_currency == "EUR"
    assert eur_card.budget_rub_estimate is None  # never converted
    assert repo.get_lead(rub_id).budget_rub_estimate == 60000.0

    # Hard v5: EUR is never shown in search, even with legacy bypass flags.
    assert eur_id not in {c.id for c in repo.search_leads(LeadFilters(fresh_days=None))}
    for flt in (
        LeadFilters(include_unsupported_currency=True, contact_group="all", fresh_days=None),
        LeadFilters(budget="stated", include_unsupported_currency=True, contact_group="all", fresh_days=None),
        LeadFilters(budget="eur", include_unsupported_currency=True, contact_group="all", fresh_days=None),
    ):
        assert eur_id not in {c.id for c in repo.search_leads(flt)}


# ---------------------------------------------------------------------------
# 3. Direct contact: priority, Telegram groups vs channels, marketplaces
# ---------------------------------------------------------------------------


def test_telegram_group_vs_channel_contact(make_post):
    group_post = make_post(
        HOT_GROUP, raw={"chat_kind": "group"}, author_username="buyer_group",
        author_url="https://t.me/buyer_group", **TG,
    )
    group_contact = extract_contacts(group_post)
    assert group_contact.reply_possible is True
    assert group_contact.contact_status == ContactStatus.DIRECT.value
    access = evaluate_contact("telegram", group_contact)
    assert access.direct_contact is True and access.priority == 1
    assert access.method == "Публичный Telegram username автора"
    assert access.can_write_directly.startswith("Да")
    assert access.source_category == CATEGORY_DIRECT

    channel_post = make_post(HOT_CHANNEL, raw={"chat_kind": "channel"}, **TG)
    channel_contact = extract_contacts(channel_post)
    assert channel_contact.reply_possible is False
    assert channel_contact.contact_status == ContactStatus.NOT_FOUND.value
    assert channel_contact.primary_method == "Прямой контакт не указан — открыть публикацию"
    access = evaluate_contact("telegram", channel_contact)
    assert access.direct_contact is False and access.priority == 0
    assert access.can_write_directly == "Нет: прямой контакт не найден"

    # Explicit public @username in a channel post IS a direct contact.
    channel_at = make_post(
        HOT_CHANNEL + " Пишите @buyer_public", raw={"chat_kind": "channel"}, **TG,
    )
    at_contact = extract_contacts(channel_at)
    assert at_contact.reply_possible is False
    assert at_contact.contact_status == ContactStatus.DIRECT.value
    access = evaluate_contact("telegram", at_contact)
    assert access.direct_contact is True and access.priority == 1
    assert access.method == "Публичный Telegram username"


def test_contact_priority_order(make_post):
    # 3 — public email
    email_post = make_post("Нужен парсер на Python. Бюджет 30000 ₽. Связь: buyer@company.ru", **TG)
    email_contact = extract_contacts(email_post)
    assert email_contact.contact_status == ContactStatus.EMAIL.value
    access = evaluate_contact("telegram", email_contact)
    assert access.direct_contact is True and access.priority == 3
    assert access.method == "Публичный email"

    # 5 — public form
    form_post = make_post("Нужен парсер на Python. Бюджет 30000 ₽. Заполните форму: https://forms.gle/abc123def", **TG)
    form_contact = extract_contacts(form_post)
    assert form_contact.contact_status == ContactStatus.FORM.value
    access = evaluate_contact("telegram", form_contact)
    assert access.direct_contact is True and access.priority == 5
    assert access.method == "Публичная форма связи"

    # 6 — reply in open sources (Reddit, HN, GitHub)
    assert REPLY_DIRECT_SOURCES == {"reddit", "hackernews", "github"}
    for source, label in (("reddit", "Reddit"), ("hackernews", "Hacker News"), ("github", "GitHub")):
        post = make_post(HOT_REDDIT, source=source, source_label=label)
        contact = extract_contacts(post)
        assert contact.reply_possible is True
        assert contact.contact_status == ContactStatus.REPLY.value
        access = evaluate_contact(source, contact)
        assert access.direct_contact is True and access.priority == 6, source
        assert access.method == "Можно оставить ответ под объявлением"
        assert access.can_write_directly == "Через ответ под публикацией"
        assert access.source_category == CATEGORY_DIRECT_REG

    # A public Reddit author profile is an even more direct way (priority 4).
    reddit_profile = extract_contacts(
        make_post(HOT_REDDIT, source="reddit", source_label="Reddit", author_username="buyer_reddit")
    )
    assert reddit_profile.contact_status == ContactStatus.DIRECT.value
    reddit_access = evaluate_contact("reddit", reddit_profile)
    assert reddit_access.direct_contact is True and reddit_access.priority == 4
    assert reddit_access.method == "Публичный профиль с возможностью написать"


def test_marketplaces_limited_never_direct(make_post):
    for source, label in (("fl_ru", "FL.ru"), ("freelancehunt", "Freelancehunt"), ("freelancer", "Freelancer.com")):
        post = make_post(
            FL_ORDER + " Telegram: @buyer_demo, email: buyer@company.ru, https://t.me/buyer_tg",
            source=source, source_label=label, is_order_listing=True,
        )
        contact = extract_contacts(post)
        access = evaluate_contact(source, contact)
        assert access.platform_limited is True, source
        assert access.direct_contact is False, source
        assert access.priority == 0, source
        assert access.rating_required is True, source
        assert access.source_category == CATEGORY_LIMITED, source
        assert "ограничен" in access.method.lower(), source


# ---------------------------------------------------------------------------
# 4. Source categories / adapters
# ---------------------------------------------------------------------------


def test_source_categories_and_enabled_adapters(settings):
    from bidloom.source_policy import (
        CATEGORY_DIRECT_REG as DIRECT_REG,
        CATEGORY_LIMITED as LIMITED,
        source_category,
        source_info,
        source_table,
    )

    assert source_category("telegram") == CATEGORY_DIRECT
    assert source_category("reddit") == DIRECT_REG
    assert source_category("hackernews") == DIRECT_REG
    assert source_category("github") == DIRECT_REG
    assert source_category("fl_ru") == LIMITED
    assert source_category("freelancehunt") == LIMITED
    assert source_category("freelancer") == LIMITED
    assert source_category("web_search") == LIMITED
    assert source_info("telegram")["main"] is True
    assert source_info("fl_ru")["main"] is False

    table = source_table()
    categories = {row["key"]: row["category"] for row in table}
    assert categories["telegram"] == CATEGORY_DIRECT
    assert categories["fl_ru"] == LIMITED
    # The table distinguishes main and limited sources for the diagnostics UI.
    assert {row["key"] for row in table if row["main"]} == {"telegram", "reddit", "hackernews", "github", "rss"}

    enabled = {a.key for a in build_enabled_adapters(settings)}
    assert "telegram" in enabled and "github" in enabled and "reddit" in enabled
    assert "hackernews" in enabled and "rss" in enabled
    assert not ({"fl_ru", "freelancehunt", "freelancer", "web_search"} & enabled)


# ---------------------------------------------------------------------------
# 5. Direct contact in the main pipeline / views
# ---------------------------------------------------------------------------


def test_no_direct_contact_goes_to_separate_section(repo, settings, make_post):
    now = utcnow()
    group_id, *_ = add_lead(
        repo, make_post, HOT_GROUP, published_at=now - timedelta(hours=2),
        raw={"chat_kind": "group"}, author_username="buyer_group", **TG,
    )
    channel_id, *_ = add_lead(
        repo, make_post, HOT_CHANNEL, published_at=now - timedelta(hours=1),
        raw={"chat_kind": "channel"}, **TG,
    )

    main_ids = {c.id for c in repo.query_view("all", min_show=0, best_min=0)}
    assert main_ids == {group_id}
    assert channel_id not in {c.id for c in repo.query_view("best_direct", min_show=0, best_min=0)}
    assert channel_id not in {c.id for c in repo.query_view("telegram", min_show=0, best_min=0)}
    no_contact = [c.id for c in repo.query_view("no_contact", min_show=0, best_min=0)]
    assert no_contact == [channel_id]

    channel_card = repo.get_lead(channel_id)
    group_card = repo.get_lead(group_id)
    assert channel_card.direct_contact is False
    assert channel_card.contact_status == ContactStatus.NOT_FOUND.value
    assert channel_card.is_commercial and channel_card.lead_type == "order"
    assert group_card.direct_contact is True

    # Score: no contactability points, lower than the same order in a group.
    assert channel_card.score_breakdown["contactability"] == 0.0
    assert group_card.score_breakdown["contactability"] == WEIGHTS["contactability"]
    assert channel_card.score < group_card.score

    # Searching main lists only ever shows direct-contact leads.
    f = LeadFilters()
    ids = {c.id for c in repo.search_leads(f)}
    assert group_id in ids and channel_id not in ids
    ids_none = {c.id for c in repo.search_leads(LeadFilters(contact_group="none"))}
    assert ids_none == {group_id}  # contact_group flag cannot disable the direct-contact rule


# ---------------------------------------------------------------------------
# 6. Sections and freshness windows
# ---------------------------------------------------------------------------


def test_main_sections_and_freshness(repo, make_post):
    now = utcnow()
    tg_today, *_ = add_lead(
        repo, make_post, HOT_GROUP, published_at=now - timedelta(hours=2),
        raw={"chat_kind": "group"}, author_username="buyer_tg", **TG,
    )
    reddit_usd, *_ = add_lead(
        repo, make_post, HOT_REDDIT, published_at=now - timedelta(days=2),
        author_username="buyer_reddit", **REDDIT,
    )
    tg_nobudget, *_ = add_lead(
        repo, make_post, NO_BUDGET, published_at=now - timedelta(hours=3),
        raw={"chat_kind": "group"}, author_username="buyer_sheets", **TG,
    )
    no_contact_id, *_ = add_lead(
        repo, make_post, HOT_CHANNEL, published_at=now - timedelta(hours=1),
        raw={"chat_kind": "channel"}, **TG,
    )
    tg_old, *_ = add_lead(
        repo, make_post, OLD_ORDER, published_at=now - timedelta(days=12),
        raw={"chat_kind": "group"}, author_username="buyer_old", **TG,
    )
    noncommercial_id, *_ = add_lead(
        repo, make_post, DISCUSSION, published_at=now - timedelta(hours=1), **HN,
    )
    limited_id, *_ = add_lead(
        repo, make_post, FL_ORDER, published_at=now - timedelta(hours=1),
        source="fl_ru", source_label="FL.ru", is_order_listing=True,
    )
    eur_id, *_ = add_lead(
        repo, make_post, EUR_ORDER, published_at=now - timedelta(hours=1),
        raw={"chat_kind": "group"}, author_username="buyer_eur", **TG,
    )

    def ids(view, **kw):
        kw.setdefault("min_show", 0)
        kw.setdefault("best_min", 0)
        return {c.id for c in repo.query_view(view, **kw)}

    assert ids("all") == {tg_today, reddit_usd, tg_nobudget}
    assert ids("best_direct") == {tg_today, reddit_usd, tg_nobudget}
    assert ids("today") == {tg_today, tg_nobudget}
    assert ids("budget") == {tg_today, reddit_usd}
    assert ids("budget_rub") == {tg_today}
    assert ids("budget_usd") == {reddit_usd}
    assert ids("no_budget") == {tg_nobudget}
    assert ids("ru") == {tg_today, tg_nobudget}
    assert ids("en") == {reddit_usd}
    assert ids("telegram") == {tg_today, tg_nobudget}
    assert ids("telegram_budget") == {tg_today}
    assert ids("other") == {reddit_usd}
    assert ids("no_contact") == {no_contact_id}
    assert ids("old") == {tg_old}
    assert ids("commercial") == {tg_today, reddit_usd, tg_nobudget}
    # Never in main lists: non-commercial, limited marketplace, unsupported currency, old, no-contact.
    main = ids("all")
    for excluded in (no_contact_id, tg_old, noncommercial_id, limited_id, eur_id):
        assert excluded not in main
    assert ids("noncommercial") == {noncommercial_id}
    assert ids("best_direct", best_min=75) == {tg_today, reddit_usd}
    assert ids("best_direct", best_min=0) == {tg_today, reddit_usd, tg_nobudget}

    counts = repo.view_counts(min_show=0, best_min=0)
    assert counts["all"] == 3 and counts["best_direct"] == 3 and counts["today"] == 2
    assert counts["budget"] == 2 and counts["budget_rub"] == 1 and counts["budget_usd"] == 1
    assert counts["no_budget"] == 1 and counts["ru"] == 2 and counts["en"] == 1
    assert counts["telegram"] == 2 and counts["no_contact"] == 1 and counts["old"] == 1

    # Freshness filter windows on search: 24h / 3 / 7 / 14 / 30 days.
    def search_ids(**kw):
        return {c.id for c in repo.search_leads(LeadFilters(**kw))}

    assert search_ids(days=1) == {tg_today, tg_nobudget}
    assert search_ids(fresh_days=3) == {tg_today, reddit_usd, tg_nobudget}
    assert search_ids(fresh_days=7) == {tg_today, reddit_usd, tg_nobudget}
    assert search_ids(fresh_days=14) == {tg_today, reddit_usd, tg_nobudget, tg_old}
    assert search_ids(fresh_days=30) == {tg_today, reddit_usd, tg_nobudget, tg_old}
    assert search_ids(fresh_days=None) == {tg_today, reddit_usd, tg_nobudget, tg_old}
    assert tg_old in search_ids(fresh_days=None, older_than_days=7)
    assert tg_old in search_ids(fresh_days=14, older_than_days=7)
    assert tg_today not in search_ids(fresh_days=14, older_than_days=7)
    assert tg_old not in search_ids(fresh_days=None, date_field="published", days=None, older_than_days=30)

    # Old leads are not in the default main list.
    default_ids = {c.id for c in repo.search_leads(LeadFilters())}
    assert tg_old not in default_ids and no_contact_id not in default_ids

    # Favorites / archive still work on the strict visibility base.
    repo.set_status(tg_today, LeadStatus.ARCHIVED)
    assert repo.toggle_favorite(reddit_usd) is True
    assert tg_today not in ids("all") and tg_today in ids("archive")
    assert reddit_usd in ids("favorites")
    assert tg_today not in ids("favorites")


def test_scoring_v4_weights_and_components(repo, make_post):
    assert sum(WEIGHTS.values()) == 100.0
    post = make_post(
        HOT_GROUP, raw={"chat_kind": "group"}, author_username="buyer_group", **TG,
    )
    contact = extract_contacts(post)
    analysis = analyze_heuristics(post, contact)
    breakdown = score_lead(post, analysis, contact)
    assert breakdown.intent == round(WEIGHTS["intent"] * analysis.intent_score, 2)
    assert breakdown.specificity == round(WEIGHTS["specificity"] * analysis.specificity_score, 2)
    assert breakdown.budget == WEIGHTS["budget"]
    assert breakdown.freshness == WEIGHTS["freshness"]
    assert breakdown.contactability == WEIGHTS["contactability"]
    assert breakdown.competition == WEIGHTS["competition"]
    assert breakdown.feasibility == round(WEIGHTS["feasibility"] * analysis.feasibility_score, 2)
    assert breakdown.deal_probability > 0
    assert breakdown.base_total == round(
        breakdown.intent + breakdown.specificity + breakdown.budget + breakdown.freshness
        + breakdown.contactability + breakdown.competition + breakdown.feasibility
        + breakdown.deal_probability,
        2,
    )
    assert breakdown.total == round(breakdown.base_total + breakdown.feedback_adjustment - breakdown.penalty, 2)
    assert len(breakdown.explanations) >= 8


# ---------------------------------------------------------------------------
# 7. Notifications only for suitable direct orders
# ---------------------------------------------------------------------------


def test_notifications_only_for_direct_fresh_rub_usd_orders(repo, make_post):
    now = utcnow()
    tg_today, *_ = add_lead(
        repo, make_post, HOT_GROUP, published_at=now - timedelta(hours=2),
        raw={"chat_kind": "group"}, author_username="buyer_tg", **TG,
    )
    reddit_usd, *_ = add_lead(
        repo, make_post, HOT_REDDIT, published_at=now - timedelta(days=2),
        author_username="buyer_reddit", **REDDIT,
    )
    tg_nobudget, *_ = add_lead(
        repo, make_post, NO_BUDGET, published_at=now - timedelta(hours=3),
        raw={"chat_kind": "group"}, author_username="buyer_sheets", **TG,
    )
    no_contact_id, *_ = add_lead(
        repo, make_post, HOT_CHANNEL, published_at=now - timedelta(hours=1),
        raw={"chat_kind": "channel"}, **TG,
    )
    tg_old, *_ = add_lead(
        repo, make_post, OLD_ORDER, published_at=now - timedelta(days=12),
        raw={"chat_kind": "group"}, author_username="buyer_old", **TG,
    )
    limited_id, *_ = add_lead(
        repo, make_post, FL_ORDER, published_at=now - timedelta(hours=1),
        source="fl_ru", source_label="FL.ru", is_order_listing=True,
    )
    eur_id, *_ = add_lead(
        repo, make_post, EUR_ORDER, published_at=now - timedelta(hours=1),
        raw={"chat_kind": "group"}, author_username="buyer_eur", **TG,
    )
    discussion_id, *_ = add_lead(
        repo, make_post, DISCUSSION, published_at=now - timedelta(hours=1), **HN,
    )

    notified_ids = {
        c.id for c in repo.leads_for_notification(0.0, limit=50, lead_types=["order"])
    }
    assert notified_ids == {tg_today, reddit_usd, tg_nobudget}
    for excluded in (no_contact_id, tg_old, limited_id, eur_id, discussion_id):
        assert excluded not in notified_ids


# ---------------------------------------------------------------------------
# 8. Migration v3 -> v4: re-extract contacts from saved publications
# ---------------------------------------------------------------------------


def test_migration_v3_to_v4_reextracts_telegram_contacts(repo, settings, make_post):
    now = utcnow()
    group_id, group_post, *_ = add_lead(
        repo, make_post, HOT_GROUP, published_at=now - timedelta(hours=1),
        raw={"chat_kind": "group"}, author_username="buyer_group",
        author_url="https://t.me/buyer_group", **TG,
    )
    channel_id, channel_post, *_ = add_lead(
        repo, make_post, HOT_CHANNEL, published_at=now - timedelta(hours=1),
        raw={"chat_kind": "channel"}, **TG,
    )

    # Simulate the old v3 state: contact_json contains only a reply method with
    # no reply_possible flag, direct_contact=0, old language detection result.
    old_contact = ContactInfo(
        primary_method="Открыть публикацию в Telegram (ответ в комментариях, если открыты)",
        reply_url=group_post.url,
        methods=[
            ContactMethod(
                kind="reply",
                label="Открыть публикацию в Telegram (ответ в комментариях, если открыты)",
                value=group_post.url,
                url=group_post.url,
                is_public=True,
                origin="platform",
            )
        ],
    )
    with repo.connect() as conn:
        conn.execute(
            """UPDATE leads SET contact_json = ?, contact_status = 'reply', direct_contact = 0,
                      language = 'other' WHERE id IN (?, ?)""",
            (old_contact.model_dump_json(), group_id, channel_id),
        )
        conn.execute(
            "UPDATE posts SET detected_language = 'other' WHERE external_id IN (?, ?)",
            (group_post.external_id, channel_post.external_id),
        )
        conn.execute("PRAGMA user_version = 3")

    upgraded = Database(settings.resolved_db_path)

    group_card = upgraded.get_lead(group_id)
    assert group_card is not None
    assert group_card.direct_contact is True
    assert group_card.contact_status == ContactStatus.DIRECT.value
    assert group_card.language == "ru"
    assert group_card.contact.reply_possible is True
    assert any(m.kind == "profile" for m in group_card.contact.methods)
    assert any(m.kind == "profile" and m.value == "@buyer_group" for m in group_card.contact.methods)

    channel_card = upgraded.get_lead(channel_id)
    assert channel_card is not None
    assert channel_card.direct_contact is False
    assert channel_card.contact_status == ContactStatus.NOT_FOUND.value
    assert channel_card.contact.reply_possible is False
    assert channel_card.language == "ru"
    assert channel_card.contact.primary_method == "Прямой контакт не указан — открыть публикацию"

    with upgraded.connect() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 5
        rows = conn.execute(
            "SELECT detected_language FROM posts WHERE external_id IN (?, ?)",
            (group_post.external_id, channel_post.external_id),
        ).fetchall()
        assert {r["detected_language"] for r in rows} == {"ru"}

    # Idempotent: a second startup on version 4 keeps whatever is stored and
    # does not re-run the one-time contact re-extraction.
    with upgraded.connect() as conn:
        conn.execute(
            "UPDATE leads SET contact_json = ?, direct_contact = 0 WHERE id = ?",
            (old_contact.model_dump_json(), group_id),
        )
    reopened = Database(settings.resolved_db_path)
    card = reopened.get_lead(group_id)
    assert card is not None and card.direct_contact is False


def test_count_events_matches_inserted_events(settings):
    repo = Database(settings.resolved_db_path)
    before = repo.count_events()
    repo.add_event("test", "count_events smoke")
    repo.add_event("test", "count_events smoke 2", level="warning")
    assert repo.count_events() == before + 2
