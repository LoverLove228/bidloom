from __future__ import annotations

import sqlite3
import time
from datetime import timedelta
from pathlib import Path

import pytest

from bidloom.ai.analyzer import HybridAnalyzer
from bidloom.ai.contacts import extract_contacts
from bidloom.ai.geo import detect_country
from bidloom.ai.heuristics import analyze_heuristics
from bidloom.ai.reply_generator import ReplyGenerator
from bidloom.ai.scorer import score_lead
from bidloom.config import apply_db_overrides, live_settings, save_config_overrides, write_env_value
from bidloom.jobs import SearchJobManager
from bidloom.models import (
    ContactStatus,
    LeadFilters,
    LeadStatus,
    LeadType,
    ReplyStyle,
    ReplyVariant,
)
from bidloom.notifier import (
    KEY_NOTIFY_LAST_SENT,
    TelegramNotifier,
    get_notify_config,
    save_notify_config,
)
from bidloom.pipeline import CollectionPipeline, RunReport
from bidloom.services import prepare_reply_variants, regenerate_reply
from bidloom.source_config import SourceConfigError, SourceConfigStore
from bidloom.sources.base import SourceAdapter
from bidloom.utils import utcnow


def analyze(make_post, text: str, **kwargs):
    post = make_post(text, **kwargs)
    contact = extract_contacts(post)
    return analyze_heuristics(post, contact), post, contact


def add_lead(repo, make_post, text, *, source="fl_ru", source_label="FL.ru", **kwargs):
    post = make_post(text, source=source, source_label=source_label, **kwargs)
    post_id, created = repo.insert_post(post)
    assert created
    contact = extract_contacts(post)
    analysis = analyze_heuristics(post, contact)
    breakdown = score_lead(post, analysis, contact)
    lead_id = repo.save_lead(post_id, analysis, breakdown, contact)
    repo.mark_post_processed(post_id)
    return lead_id, post, analysis, contact, breakdown


# ---------------------------------------------------------------------------
# Publication types
# ---------------------------------------------------------------------------

def test_publication_types_are_separated(make_post):
    vacancy = analyze(make_post, "Вакансия: Senior Python Developer. Полная занятость, salary 5000 USD, присылайте резюме на hr@company.test. Remote.")[0]
    assert vacancy.lead_type == LeadType.VACANCY
    assert vacancy.is_commercial_request is False
    assert vacancy.budget.stated is False  # salary is not a project budget
    assert any("вакансия" in s.lower() for s in vacancy.facts + [vacancy.reasoning])

    en_vacancy = analyze(make_post, "Hiring: Senior Python Developer (remote). Full-time position, salary $5000/month, benefits, apply now with your resume.")[0]
    assert en_vacancy.lead_type == LeadType.VACANCY and not en_vacancy.is_commercial_request

    free_help = analyze(make_post, "Помогите бесплатно: нужен сайт для некоммерческого проекта, кто может помочь?")[0]
    assert free_help.lead_type == LeadType.FREE_HELP and not free_help.is_commercial_request

    idea = analyze(make_post, "Есть идея стартапа: маркетплейс для аренды инструментов. Что думаете об идее, стоит ли делать?")[0]
    assert idea.lead_type == LeadType.IDEA and not idea.is_commercial_request

    ad = analyze(make_post, "How To Hire Developers For Startups – A Definitive Guide. This complete guide explains how to hire developers for your business.")[0]
    assert ad.lead_type == LeadType.AD and not ad.is_commercial_request

    spam = analyze(make_post, "Заработок в интернете без вложений! Пассивный доход, пиши в лс заработок.")[0]
    assert spam.lead_type == LeadType.SPAM and not spam.is_commercial_request

    educational = analyze(make_post, "Хочу научиться писать Telegram-ботов на Python. С чего начать, что почитать? Это для учёбы.")[0]
    assert educational.lead_type == LeadType.EDUCATIONAL and not educational.is_commercial_request

    collab = analyze(make_post, "Ищу сооснователя-разработчика в стартап. Предлагаю сотрудничество и долю в проекте.")[0]
    assert collab.lead_type == LeadType.COLLABORATION and not collab.is_commercial_request

    closed = analyze(make_post, "Ищу разработчика для Telegram-бота. Бюджет 50000 руб. Вопрос закрыт: исполнитель уже найден.")[0]
    assert closed.lead_type == LeadType.CLOSED and not closed.is_commercial_request

    discussion = analyze(make_post, "What is the best framework for Telegram bots in 2026? Thoughts?")[0]
    assert discussion.lead_type == LeadType.DISCUSSION and not discussion.is_commercial_request

    seller = analyze(make_post, "[For Hire] Python developer, automation and bots. Hire me!")[0]
    assert seller.lead_type == LeadType.SELLER_OFFER and not seller.is_commercial_request

    order = analyze(make_post, "Ищу исполнителя для разработки Telegram-бота. Бюджет: 45 000 ₽. Срочно! Пишите @buyer_demo")[0]
    assert order.lead_type == LeadType.ORDER and order.is_commercial_request is True

    listing_order = analyze(make_post, "Разработка Telegram-бота на Python для магазина. Нужен бот для заказов.", is_order_listing=True)[0]
    assert listing_order.lead_type == LeadType.ORDER and listing_order.is_commercial_request


def test_real_world_false_positive_patterns_are_rejected(make_post):
    non_it_listings = [
        "Education Psychology Mixed-Methods Analysis. I need a 4,000-word quantitative and qualitative analysis using interview responses. Jobs: Academic Writing, Qualitative Research, Research Writing.",
        "Manage 245D Home Care Operations. I need an experienced remote operations manager for staff scheduling, billing, payroll and administrative support.",
        "Drive Website Signups Through Affiliate Marketing. I need affiliate marketers to bring targeted traffic and genuine signups. Jobs: Lead Generation, SEO, Link Building.",
        "Увольнение из компании по сокращению. Хочу уволиться по сокращению, в трудовом договоре указана зп 150 000 руб., нужна юридическая консультация.",
        "Веб-дизайнер (Бюджет: 30 000 ₽). Придумать новый стиль сайта-рейтинга, сделать современный дизайн интерфейса.",
        "Проверьте онлайн-сервис глазами владельца сайта (1 час) - 700UAH. Представьте, что вы впервые зашли на сайт, разберитесь сами, как обычный посетитель.",
        "Схема обвязки (аксонометрия + P&ID) и ведомость материалов: битумная ёмкость, цистерна ЛВЖ и реактор. Требуется разработать монтажную схему в PDF.",
        "Раскрутка сайта. Создал сайт студии по разработке веб-сайтов, нужна раскрутка сайта и продвижение.",
        "ZecHub bounty: Traducción de Inglés a Español | Zcash Shielded News 49. Category: Writing and Research. Realiza la traducción de inglés a español.",
    ]
    for text in non_it_listings:
        a = analyze(make_post, text, is_order_listing=True)[0]
        assert a.feasibility_score < 0.25, (text[:60], a.feasibility_score, a.service_category, a.facts)

    # Bot for marketing stays a real dev task
    bot = analyze(make_post, "Разработка Telegram-бота для рекламы и продвижения магазина. Нужен бот, который делает рассылку акций и собирает заказы.", is_order_listing=False)[0]
    assert bot.is_commercial_request and bot.feasibility_score >= 0.55 and bot.lead_type == LeadType.ORDER

    # Automated bounty digest / meta issue / partnership / false-positive issue are not orders
    digest = analyze(make_post, "🎯 Bounty Alert: 15 New Opportunityies found. ### Active Bounty Scan Results. #### 1. [Team contracts](https://github.com/x/y/issues/1) - Repository: x/y — Budget $12 - $2026.", source="github")[0]
    assert digest.lead_type == LeadType.SPAM and not digest.is_commercial_request
    meta = analyze(make_post, 'Add a false-positive allowlist by company: "Nir Geier is looking for a full-stack developer" at a known company should not score high. Task from epic 02 Pipeline & Data Quality.', source="github")[0]
    assert not meta.is_commercial_request and meta.lead_type == LeadType.SPAM
    partner = analyze(make_post, "Looking for a Filipino Developer / IT Partner to Build Something Together. I’m looking for a reliable person interested in working together, building new projects over the long term.", source="github")[0]
    assert partner.lead_type == LeadType.COLLABORATION and not partner.is_commercial_request


def test_llm_cannot_override_hard_types(make_post, settings):
    from bidloom.ai.analyzer import LLMAnalysisOutput

    vac = make_post("Вакансия: Python Developer. Полная занятость, salary 4000 USD, benefits, apply now.", source="fl_ru", source_label="FL.ru")
    contact = extract_contacts(vac)
    heuristic = analyze_heuristics(vac, contact)
    assert heuristic.lead_type == LeadType.VACANCY
    analyzer = HybridAnalyzer(settings.model_copy(update={"llm_enabled": True}), client=None)
    out = LLMAnalysisOutput.model_validate({"is_commercial_request": True, "lead_type": "order", "intent_score": 0.95, "feasibility_score": 0.9})
    merged = analyzer._merge(vac, heuristic, out)
    assert merged.is_commercial_request is False and merged.lead_type == LeadType.VACANCY
    assert merged.intent_score <= 0.35


def test_llm_can_recognize_order_in_soft_context(make_post, settings):
    from bidloom.ai.analyzer import LLMAnalysisOutput

    post = make_post("У нас небольшой сервис. Хотим, чтобы заявки с сайта сами попадали в таблицу. Сейчас всё переносим руками. Сколько это может стоить?", source="fl_ru", source_label="FL.ru")
    contact = extract_contacts(post)
    heuristic = analyze_heuristics(post, contact)
    analyzer = HybridAnalyzer(settings.model_copy(update={"llm_enabled": True}), client=None)
    out = LLMAnalysisOutput.model_validate({"is_commercial_request": True, "lead_type": "order", "intent_score": 0.82, "specificity_score": 0.7, "service_category": "automation", "feasibility_score": 0.9, "confidence": 0.8})
    merged = analyzer._merge(post, heuristic, out)
    assert merged.is_commercial_request is True and merged.lead_type == LeadType.ORDER

    # Conversely, LLM can recognize that a keyword-matching post is only an idea.
    post2 = make_post("Нужен разработчик для стартапа. Есть идея сервиса, что думаете, стоит ли делать? Ищу мнение.", source="fl_ru", source_label="FL.ru")
    h2 = analyze_heuristics(post2, extract_contacts(post2))
    out2 = LLMAnalysisOutput.model_validate({"is_commercial_request": False, "lead_type": "idea", "intent_score": 0.2, "feasibility_score": 0.6, "confidence": 0.8})
    merged2 = analyzer._merge(post2, h2, out2)
    assert merged2.is_commercial_request is False and merged2.lead_type == LeadType.IDEA


# ---------------------------------------------------------------------------
# Country + contacts
# ---------------------------------------------------------------------------

def test_country_detection():
    assert detect_country("Location: Austin, USA\nRemote: Yes\nTechnologies: Python") == "US"
    assert detect_country("Location: Berlin, Germany | Remote") == "DE"
    assert detect_country("Мы находимся в Украине, ищем разработчика") == "UA"
    assert detect_country("Ищем разработчика. Клиенты из США и Европы.") is None  # two countries -> ambiguous
    assert detect_country("Нужен бот для магазина в Москве") == "RU"
    assert detect_country("Нужен Telegram-бот без указания географии") is None


def test_country_is_assumption_not_fact(make_post):
    a = analyze(make_post, "Мы находимся в Польше. Ищу разработчика для автоматизации отчётов в Excel.")[0]
    assert a.country == "PL"
    assert any("Страна/регион" in s for s in a.assumptions)
    assert not any("Польш" in f for f in a.facts)


def test_contact_statuses_and_public_form(make_post):
    cases = [
        ("Пишите @buyer_tg по задаче", ContactStatus.DIRECT),
        ("Связь: buyer@company.ru", ContactStatus.EMAIL),
        ("Заполните форму связи: https://forms.gle/abc123", ContactStatus.FORM),
        ("Форма связи: https://example.org/intake", ContactStatus.FORM),
        ("Связь через t.me/buyer_tg или buyer@company.ru", ContactStatus.DIRECT),
    ]
    for text, expected in cases:
        contact = extract_contacts(make_post(f"Нужен Telegram-бот. {text}", source="fl_ru", source_label="FL.ru", url="https://fl.ru/x"))
        assert contact.contact_status == expected, (text, contact.methods)

    reply_only = extract_contacts(make_post("Нужен Telegram-бот. Обсудим в комментариях.", source="fl_ru", source_label="FL.ru", url="https://fl.ru/x"))
    # v4: a marketplace reply is NOT a direct contact method (bids/ratings).
    assert reply_only.contact_status == ContactStatus.NOT_FOUND
    assert reply_only.reply_possible is False
    assert reply_only.copy_value() == "https://fl.ru/x"
    direct = extract_contacts(make_post("Нужен бот. @buyer_tg", source="fl_ru", source_label="FL.ru", url="https://fl.ru/x"))
    assert direct.copy_value() == "@buyer_tg"
    email = extract_contacts(make_post("Нужен бот. buyer@company.ru", source="fl_ru", source_label="FL.ru", url="https://fl.ru/x"))
    assert email.copy_value() == "buyer@company.ru"
    empty = extract_contacts(make_post("Нужен бот. Без контактов.", url=""))
    assert empty.contact_status in {ContactStatus.REPLY, ContactStatus.NOT_FOUND}


# ---------------------------------------------------------------------------
# Filters, search, sorting
# ---------------------------------------------------------------------------

def test_combined_filters_search_and_sorting(repo, make_post):
    from bidloom.contact_policy import evaluate_contact

    now = utcnow()
    lead_ru, *_ = add_lead(
        repo, make_post,
        "Мы в Москве. Ищу исполнителя для разработки Telegram-бота с оплатой. Бюджет: 60 000 ₽. Срочно! Пишите @buyer_tg",
        source="telegram", source_label="Telegram",
        published_at=now - timedelta(hours=2),
    )
    lead_en, *_ = add_lead(
        repo, make_post,
        "Location: Austin, USA. Looking for a Python developer to build a parser. Budget $500. Contact me at buyer@company.com",
        source="hackernews", source_label="Hacker News", published_at=now - timedelta(days=2),
    )
    lead_ua, *_ = add_lead(
        repo, make_post,
        "Семантическое ядро для расширения сайта - 900UAH. Нужно собрать и кластеризовать семантическое ядро для сайта. Украина.",
        source="freelancehunt", source_label="Freelancehunt", is_order_listing=True,
        published_at=now - timedelta(days=5),
    )
    lead_disc, *_ = add_lead(
        repo, make_post,
        "What is the best Telegram bot framework? Thoughts?", source="hackernews", source_label="Hacker News",
    )
    lead_hidden, *_ = add_lead(
        repo, make_post,
        "Нужен сайт-визитка на WordPress. Бюджет: 30 000 ₽. Пишите @hidden_buyer",
        source="telegram", source_label="Telegram", published_at=now,
    )
    repo.set_status(lead_hidden, LeadStatus.HIDDEN)

    def ids(**kwargs):
        f = LeadFilters(**kwargs)
        return [c.id for c in repo.search_leads(f)]

    # v4 defaults: only main sources, direct contact, RU/EN, RUB/USD, fresh 7 days.
    assert set(ids()) == {lead_ru, lead_en}
    assert ids(sources=["telegram"]) == [lead_ru]
    assert lead_en not in ids(sources=["telegram"])
    assert set(ids(languages=["en"])) == {lead_en}
    assert ids(countries=["US"]) == [lead_en]
    assert ids(countries=["RU"]) == [lead_ru]
    # A limited marketplace with an unsupported currency (UAH) is hidden by default
    # and never leaks into search even with legacy bypass flags.
    assert ids(countries=["UA"]) == []
    assert ids(countries=["UA"], include_limited_sources=True, include_unsupported_currency=True, contact_group="all") == []
    assert ids(countries=["UA"], include_limited_sources=True, include_unsupported_currency=True, contact_group="all", include_noncommercial=True, fresh_days=None) == []
    # Non-commercial / limited leads never bypass the hard filters.
    assert lead_disc not in ids(services=["telegram_bot"], contact_group="all", include_noncommercial=True)
    assert lead_ru in ids(services=["telegram_bot"])
    assert ids(lead_types=["discussion"]) == []
    assert ids(lead_types=["discussion"], contact_group="all", include_noncommercial=True) == []
    assert lead_hidden not in ids()  # hidden excluded by default
    assert lead_hidden in ids(include_hidden=True)
    assert ids(statuses=["hidden"]) == [lead_hidden]
    assert ids(statuses=["new"]) == sorted([lead_ru, lead_en], key=lambda x: -repo.get_lead(x).score)

    # Commercial probability and score thresholds
    assert lead_disc not in ids(min_commercial_probability=0.5)
    assert lead_ru in ids(min_commercial_probability=0.5)
    assert all(repo.get_lead(i).score >= 70 for i in ids(min_score=70))

    # v4 budget filters: RUB and USD only, never converted to each other.
    assert ids(budget="stated") == [lead_ru, lead_en]
    assert ids(budget="rub") == [lead_ru]
    assert ids(budget="usd") == [lead_en]
    assert ids(budget="not_stated") == []
    assert ids(budget="50k_150k") == [lead_ru]
    assert ids(budget="10k_50k") == []  # USD is not converted into a RUB range
    assert ids(budget="under_10k") == []
    assert ids(budget_min_rub=45000, budget_max_rub=60000) == [lead_ru]
    assert repo.get_lead(lead_ua).budget_rub_estimate is None  # UAH is never converted
    assert repo.get_lead(lead_en).budget_rub_estimate is None  # USD is never converted

    # Contacts
    assert lead_ru in ids(contact="direct")
    assert lead_en in ids(contact="email")
    assert lead_ua not in ids(contact="reply")
    assert ids(contact="direct_any") == [lead_ru, lead_en]
    # The marketplace lead is not a direct contact (bids/ratings are required).
    assert evaluate_contact(repo.get_lead(lead_ua).source, repo.get_lead(lead_ua).contact).direct_contact is False

    # Phrase search: words are AND-ed, quoted phrases are exact
    assert ids(query='"Telegram-бота"') == [lead_ru]
    assert ids(query="Python parser") == [lead_en]
    assert ids(query='"семантическое ядро"') == []
    assert ids(query='"семантическое ядро"', include_limited_sources=True, include_unsupported_currency=True, contact_group="all") == []
    assert ids(query='"Telegram-бота" Python') == []
    assert ids(query="100%_nonexistent") == []

    # Sorting
    by_date = ids(sort="published")
    assert by_date == [lead_ru, lead_en]
    by_budget = ids(sort="budget")
    assert by_budget[0] == lead_ru and set(by_budget) == {lead_ru, lead_en}
    by_contact = ids(sort="contact")
    assert by_contact == [lead_ru, lead_en]
    by_score = ids(sort="score")
    scores = [repo.get_lead(i).score for i in by_score]
    assert scores == sorted(scores, reverse=True)

    # Date windows: "discovered" vs "published" are separate fields
    assert ids(days=1) == [lead_ru]  # published within 1 day
    assert lead_ru in ids(days=1, date_field="published")
    assert lead_en not in ids(days=1, date_field="published")
    assert lead_en in ids(days=3, date_field="published")
    assert lead_ua not in ids(days=3, date_field="published")  # limited source
    assert set(ids(days=1, date_field="discovered")) == {lead_ru, lead_en}  # all discovered today
    assert lead_ru not in ids(date_from=now + timedelta(days=1))

    # Hidden leads are not in standard views, but visible in hidden view
    all_leads = {c.id for c in repo.query_view("all_leads", min_show=20, best_min=60)}
    assert lead_hidden not in all_leads and lead_ru in all_leads and lead_en in all_leads and lead_ua not in all_leads
    hidden_view = {c.id for c in repo.query_view("hidden", min_show=20, best_min=60)}
    assert hidden_view == {lead_hidden}
    assert repo.view_counts(min_show=20, best_min=60)["hidden"] == 1


# ---------------------------------------------------------------------------
# Settings overrides + .env
# ---------------------------------------------------------------------------

def test_runtime_settings_overrides_and_env_write(repo, settings, tmp_path):
    save_config_overrides(repo, {
        "llm_enabled": True, "llm_model": "qwen3:8b", "llm_max_calls_per_run": 999,
        "min_score_to_notify": 82, "user_display_name": "Алекс",
    })
    stored = repo.get_all_settings()
    assert stored["config.llm_enabled"] == "True" and stored["config.llm_max_calls_per_run"] == "200"
    live = live_settings(repo)
    assert live.llm_enabled is True and live.llm_model == "qwen3:8b"
    assert live.llm_max_calls_per_run == 200 and live.min_score_to_notify == 82.0
    assert live.user_display_name == "Алекс"

    env_copy = settings.model_copy()
    apply_db_overrides(env_copy, repo)
    assert env_copy.llm_enabled is True and env_copy.user_display_name == "Алекс"

    with pytest.raises(KeyError):
        save_config_overrides(repo, {"telegram_notify_bot_token": "secret"})  # secrets never go to DB
    with pytest.raises(ValueError):
        save_config_overrides(repo, {"user_display_name": "line1\nline2"})

    env_file = tmp_path / ".env"
    write_env_value("LLM_API_KEY", "sk-test-secret", env_path=env_file)
    write_env_value("GITHUB_TOKEN", "ghp_test", env_path=env_file)
    content = env_file.read_text(encoding="utf-8")
    assert "LLM_API_KEY=sk-test-secret" in content and "GITHUB_TOKEN=ghp_test" in content
    with pytest.raises(KeyError):
        write_env_value("PATH", "oops", env_path=env_file)


# ---------------------------------------------------------------------------
# Reply variants
# ---------------------------------------------------------------------------

def test_reply_variants_styles_ru_en(make_post, settings):
    post = make_post("Ищу исполнителя для разработки Telegram-бота. Бюджет: 45 000 ₽. Нужно принимать заказы и отправлять их в Google Sheets.")
    analysis = analyze_heuristics(post, extract_contacts(post))
    gen = ReplyGenerator(settings, FakeClient())
    variants = gen.generate_variants(post, analysis, use_llm=False)
    assert set(variants) == {"short", "detailed", "business", "friendly"}
    for style, (body, generator) in variants.items():
        assert generator == "template" and len(body) > 40, style
        assert "Telegram" in body and ("Здравствуйте" in body or "Откликаюсь" in body)
        assert "лет опыта" not in body.lower()
    assert len(variants["short"][0]) < len(variants["detailed"][0])
    assert "Предлагаю следующий подход" in variants["business"][0]
    assert "Зацепила" in variants["friendly"][0]

    # English + no budget: style variants ask about budget in detailed/business/friendly, not necessarily short
    en_post = make_post("Looking for someone to build a Telegram bot for my shop. DM me if you can help.")
    en_analysis = analyze_heuristics(en_post, extract_contacts(en_post))
    en_variants = gen.generate_variants(en_post, en_analysis, use_llm=False)
    assert all(("Hi!" in en_variants[s][0] or "Hello!" in en_variants[s][0]) for s in en_variants)
    assert "target budget" not in en_variants["short"][0].lower() or "budget" in en_variants["short"][0].lower()
    assert "budget" in en_variants["detailed"][0].lower()


def test_llm_used_for_one_variant_only(make_post, settings):
    post = make_post("Ищу исполнителя для разработки Telegram-бота. Бюджет: 45 000 ₽.")
    analysis = analyze_heuristics(post, extract_contacts(post))
    client = FakeClient(text="Здравствуйте! Соберу Telegram-бота под ваш сценарий: приём заказов, уведомления и админка. Уточните, какие статусы заказа нужны?")
    variants = ReplyGenerator(settings, client).generate_variants(post, analysis, use_llm=True)
    assert client.calls == 1
    assert variants["detailed"][1] == "qwen:qwen-test"
    assert variants["short"][1] == "template" and variants["business"][1] == "template"


class FakeClient:
    model = "qwen-test"
    is_available = True

    def __init__(self, text=""):
        self.text = text
        self.calls = 0

    def chat(self, messages, *, max_tokens=1400, temperature=None):
        self.calls += 1
        return self.text

    def chat_json(self, messages, *, max_tokens=1400):
        self.calls += 1
        return {}


def test_reply_services_variants_and_style_regeneration(repo, settings, make_post):
    lead_id, post, analysis, contact, breakdown = add_lead(repo, make_post, "Ищу исполнителя для разработки Telegram-бота. Бюджет: 45 000 ₽. Пишите @buyer_demo")
    variants = prepare_reply_variants(repo, settings, lead_id, use_llm=False)
    assert {v.style for v in variants} == {"short", "detailed", "business", "friendly"}
    card = repo.get_lead(lead_id)
    assert len(card.variants) == 4
    assert card.reply is not None and card.reply.style == ReplyStyle.DETAILED.value
    assert card.reply.body == next(v.body for v in variants if v.style == "detailed")

    # User edits active draft and saves as business style; variants table is updated too
    repo.save_reply(lead_id, "ru", "Мой деловой ответ", "manual-edit", style="business", is_user_edited=True)
    card = repo.get_lead(lead_id)
    assert card.reply.style == "business" and card.reply.is_user_edited
    assert next(v.body for v in card.variants if v.style == "business") == "Мой деловой ответ"

    # Regenerate short style without making it active -> active business draft stays untouched
    draft = regenerate_reply(repo, settings, lead_id, use_llm=False, style="short", make_active=False)
    assert draft is not None and draft.style == "business" and draft.body == "Мой деловой ответ"
    card = repo.get_lead(lead_id)
    assert next(v.body for v in card.variants if v.style == "short") != "Мой деловой ответ"

    # Regenerate friendly as active -> active draft switches to friendly
    draft2 = regenerate_reply(repo, settings, lead_id, use_llm=False, style="friendly", make_active=True)
    assert draft2 is not None and draft2.style == "friendly" and draft2.is_user_edited is False
    assert "Зацепила" in draft2.body


# ---------------------------------------------------------------------------
# Source config editor
# ---------------------------------------------------------------------------

def test_source_config_add_remove_toggle(settings):
    store = SourceConfigStore(settings)
    assert store.set_enabled("github", False) is False
    assert store.adapter_enabled("github") is False
    assert store.set_enabled("github", True) is True

    assert store.add_telegram_channel("@new_freelance_channel") == "new_freelance_channel"
    assert "new_freelance_channel" in store.telegram_channels()
    with pytest.raises(SourceConfigError):
        store.add_telegram_channel("new_freelance_channel")
    for bad in ("https://t.me/+AbCdEf", "joinchat", "x", "bad name!"):
        with pytest.raises(SourceConfigError):
            store.add_telegram_channel(bad)
    store.remove_telegram_channel("@new_freelance_channel")
    assert "new_freelance_channel" not in store.telegram_channels()
    with pytest.raises(SourceConfigError):
        store.remove_telegram_channel("new_freelance_channel")

    feed = store.add_rss_feed("https://forum.example/rss.xml", "Forum", order_listing=False)
    assert feed["label"] == "Forum"
    assert any(f["url"] == "https://forum.example/rss.xml" for f in store.rss_feeds())
    with pytest.raises(SourceConfigError):
        store.add_rss_feed("ftp://bad.example/rss")
    with pytest.raises(SourceConfigError):
        store.add_rss_feed("https://user:pass@bad.example/rss")
    store.remove_rss_feed("https://forum.example/rss.xml")
    assert not any(f["url"] == "https://forum.example/rss.xml" for f in store.rss_feeds())

    assert store.add_reddit_subreddit("r/smallbusiness") == "smallbusiness"
    assert "smallbusiness" in store.reddit_subreddits()
    store.remove_reddit_subreddit("smallbusiness")
    assert "smallbusiness" not in store.reddit_subreddits()

    store.add_github_query('"looking for a developer" in:title', "dev")
    assert any(q["q"] == '"looking for a developer" in:title' for q in store.github_queries())
    store.remove_github_query('"looking for a developer" in:title')

    store.add_hn_query("need a telegram bot")
    assert "need a telegram bot" in store.hn_queries()
    store.remove_hn_query("need a telegram bot")


def test_source_config_persists_to_json(settings):
    store = SourceConfigStore(settings)
    store.add_telegram_channel("@persisted_channel")
    fresh = SourceConfigStore(settings)
    assert "persisted_channel" in fresh.telegram_channels()
    # File must remain valid JSON
    import json

    data = json.loads(settings.resolved_sources_config_path.read_text(encoding="utf-8"))
    assert "telegram" in data


# ---------------------------------------------------------------------------
# Notifications settings
# ---------------------------------------------------------------------------

def test_notify_settings_filters_and_frequency(repo, settings, make_post, monkeypatch):
    bot_lead, *_ = add_lead(repo, make_post, "Ищу исполнителя для разработки Telegram-бота. Бюджет 60 000 ₽. Срочно! Пишите @buyer_bot", source="telegram", source_label="Telegram")
    parser_lead, *_ = add_lead(repo, make_post, "Нужен парсер товаров на Python. Бюджет 25 000 ₽. Кто может сделать? Пишите @buyer_parser", source="github", source_label="GitHub")
    third_lead, *_ = add_lead(repo, make_post, "Нужен сайт на WordPress. Бюджет 30000 ₽. Пишите @buyer_web", source="github", source_label="GitHub")

    notify_settings = settings.model_copy(update={"telegram_notify_bot_token": "123:TEST", "telegram_notify_chat_id": "999"})
    notifier = TelegramNotifier(notify_settings, repo)
    sent: list[str] = []
    monkeypatch.setattr(notifier, "send_text", lambda text: (sent.append(text) or (True, None)))

    save_notify_config(repo, enabled=False, min_score=10, top_n=5, frequency_minutes=0, sources=[], services=[])
    assert notifier.notify_new_leads().status == "skipped"
    assert repo.get_lead(bot_lead).notified_at is None

    # Only parser orders from GitHub are interesting
    save_notify_config(repo, enabled=True, min_score=10, top_n=5, frequency_minutes=0, sources=["github"], services=["parser"])
    cfg = get_notify_config(repo, notify_settings)
    assert cfg["sources"] == ["github"] and cfg["services"] == ["parser"]
    res = notifier.notify_new_leads()
    assert res.status == "sent" and res.sent_lead_ids == [parser_lead]
    assert repo.get_lead(bot_lead).notified_at is None
    assert repo.get_lead(third_lead).notified_at is None
    assert len(sent) == 1 and "Python" in sent[0] and "Связь:" in sent[0]

    # Frequency throttle: new lead appears, but digest was sent less than N minutes ago
    fourth_lead, *_ = add_lead(repo, make_post, "Срочно нужен Python-скрипт для парсинга. Бюджет 15000 ₽. Пишите @buyer_script", source="github", source_label="GitHub")
    save_notify_config(repo, enabled=True, min_score=10, top_n=5, frequency_minutes=60, sources=[], services=[])
    skipped = notifier.notify_new_leads()
    assert skipped.status == "skipped" and "мин" in skipped.message
    assert repo.get_lead(fourth_lead).notified_at is None
    assert repo.get_setting(KEY_NOTIFY_LAST_SENT)

    # With ignore_frequency (test / manual call) it sends pending leads
    forced = notifier.notify_new_leads(ignore_frequency=True)
    assert forced.status == "sent" and fourth_lead in forced.sent_lead_ids and bot_lead in forced.sent_lead_ids
    assert len(sent) == 2

    # Min score threshold is honored
    save_notify_config(repo, enabled=True, min_score=99, top_n=5, frequency_minutes=0, sources=[], services=[])
    fifth_lead, *_ = add_lead(repo, make_post, "Ищу разработчика для автоматизации. Бюджет 30000 ₽. Пишите @buyer_fifth")
    assert notifier.notify_new_leads().status == "empty"


# ---------------------------------------------------------------------------
# Background jobs + cancellation
# ---------------------------------------------------------------------------

class _FakeJobPipeline:
    def __init__(self, delay: float = 0.0, fail: bool = False, repo=None):
        self.delay = delay
        self.fail = fail
        self.repo = repo

    def run(self, *, source_keys=None, notify=True, cancel_event=None, cancel_check=None):
        if self.fail:
            raise RuntimeError("fake job failure")
        cancelled = False
        if self.delay:
            deadline = time.time() + self.delay
            while time.time() < deadline:
                if (cancel_event is not None and cancel_event.is_set()) or (cancel_check is not None and cancel_check()):
                    cancelled = True
                    break
                time.sleep(0.02)
        now = utcnow()
        return RunReport(
            started_at=now, finished_at=now, new_posts=1, commercial_leads=1,
            drafts_created=1, cancelled=cancelled, notification_status="cancelled" if cancelled else "skipped",
        )


def test_job_manager_runs_in_background_and_stops(repo, settings):
    started = []

    def factory(_settings, _repo):
        started.append(True)
        return _FakeJobPipeline(delay=0.25, repo=_repo)

    manager = SearchJobManager(repo, pipeline_factory=factory, settings_loader=lambda _repo: settings)
    assert manager.status()["running"] is False
    ok, msg = manager.start(notify=False)
    assert ok is True
    assert manager.is_running() is True
    assert manager.status()["status"] == "running"
    # start is non-blocking: we get here immediately, before the fake delay completes
    assert started  # thread started quickly
    manager.wait(5)
    st = manager.status()
    assert st["running"] is False and st["status"] == "finished"
    assert st["report"]["new_posts"] == 1 and st["report"]["cancelled"] is False
    assert "новых: 1" in st["message"]

    # Second run, stopped cooperatively
    def slow_factory(_settings, _repo):
        return _FakeJobPipeline(delay=5.0, repo=_repo)

    mgr2 = SearchJobManager(repo, pipeline_factory=slow_factory, settings_loader=lambda _repo: settings)
    assert mgr2.start(notify=False)[0] is True
    time.sleep(0.08)
    stopped, stop_msg = mgr2.request_stop()
    assert stopped is True and "Останавливаю" in stop_msg
    mgr2.wait(5)
    st2 = mgr2.status()
    assert st2["running"] is False and st2["status"] == "cancelled"
    assert st2["report"]["cancelled"] is True
    assert mgr2.request_stop()[0] is False  # nothing running now

    # Failing pipeline is reported, not hidden
    mgr3 = SearchJobManager(repo, pipeline_factory=lambda _s, _r: _FakeJobPipeline(fail=True), settings_loader=lambda _repo: settings)
    assert mgr3.start(notify=False)[0] is True
    mgr3.wait(5)
    st3 = mgr3.status()
    assert st3["status"] == "error" and "fake job failure" in st3["message"]
    assert any("fake job failure" in e["message"] for e in repo.list_events(20, errors_only=True))


class _CancellingAdapter(SourceAdapter):
    key = "cancel_src"
    label = "Cancel source"
    kind = "test"

    def __init__(self, settings, posts, cancel_event):
        super().__init__(settings, {"enabled": True})
        self.posts = posts
        self.cancel_event = cancel_event

    def fetch(self, *, limit=None):
        from bidloom.models import FetchResult

        self.cancel_event.set()  # user pressed Stop while the source was fetching
        return FetchResult(source=self.key, posts=self.posts, status="ok", raw_count=len(self.posts))


def test_pipeline_cancellation_is_cooperative(repo, settings, make_post):
    import threading

    event = threading.Event()
    posts = [make_post("Ищу исполнителя для разработки Telegram-бота. Бюджет 45000 ₽. Пишите @x_buyer", source="fl_ru", source_label="FL.ru")]
    adapter = _CancellingAdapter(settings, posts, event)
    report = CollectionPipeline(settings, repo, adapters=[adapter]).run(notify=True, cancel_event=event)
    assert report.cancelled is True
    assert report.analyzed == 0 and report.commercial_leads == 0
    assert report.notification_status == "cancelled"
    assert report.source_results and report.source_results[0].status == "partial"
    assert "Остановлено пользователем" in report.source_results[0].message
    assert repo.query_view("all", min_show=0, best_min=0) == []
    assert any("остановлен" in e["message"].lower() for e in repo.list_events(10))


# ---------------------------------------------------------------------------
# Pipeline update-existing, events
# ---------------------------------------------------------------------------

class _ListAdapter(SourceAdapter):
    key = "list_src"
    label = "List source"
    kind = "test"

    def __init__(self, settings, posts):
        super().__init__(settings, {"enabled": True})
        self.posts = list(posts)

    def fetch(self, *, limit=None):
        from bidloom.models import FetchResult

        return FetchResult(source=self.key, posts=list(self.posts), status="ok", raw_count=len(self.posts))


def test_pipeline_updates_edited_publication_and_preserves_user_state(repo, settings, make_post):
    post = make_post("Ищу исполнителя для разработки Telegram-бота. Бюджет 30000 ₽. Пишите @buyer_edit", source="telegram", source_label="Telegram")
    adapter = _ListAdapter(settings, [post])
    pipeline = CollectionPipeline(settings, repo, adapters=[adapter])
    r1 = pipeline.run(notify=False)
    assert r1.new_posts == 1
    card = repo.query_view("all_leads", min_show=0, best_min=0)[0]
    repo.toggle_favorite(card.id)
    repo.set_status(card.id, LeadStatus.PROCESSED)
    repo.save_reply(card.id, "ru", "Мой ручной ответ", "manual-edit", style="business", is_user_edited=True)

    # Publisher edits the post: budget increased
    edited = make_post("Ищу исполнителя для разработки Telegram-бота. Бюджет 55000 ₽. Срочно! Пишите @buyer_edit", source="telegram", source_label="Telegram", external_id=post.external_id, url=post.url)
    adapter.posts = [edited]
    r2 = pipeline.run(notify=False)
    assert r2.new_posts == 0 and r2.updated_posts == 1 and r2.duplicates == 0
    updated = repo.get_lead(card.id)
    assert updated.budget_max == 55000 and updated.budget_stated
    assert updated.is_favorite is True and updated.status == "processed"  # user state preserved
    assert updated.reply.body == "Мой ручной ответ" and updated.reply.is_user_edited  # user draft preserved
    assert updated.score >= card.score

    # Same content again -> duplicate, no update
    r3 = pipeline.run(notify=False)
    assert r3.updated_posts == 0 and r3.duplicates == 1

    # Source failure events are visible in the error log
    from bidloom.models import FetchResult

    class FailAdapter(SourceAdapter):
        key = "fail_src"
        label = "Fail source"
        kind = "test"

        def fetch(self, *, limit=None):
            return FetchResult(source=self.key, status="unavailable", error="HTTP 503 test failure")

    r4 = CollectionPipeline(settings, repo, adapters=[FailAdapter(settings, {"enabled": True})]).run(notify=False)
    assert r4.errors == 1
    errors = repo.list_events(20, errors_only=True)
    assert any("HTTP 503 test failure" in e["message"] for e in errors)


# ---------------------------------------------------------------------------
# Database management
# ---------------------------------------------------------------------------

def test_database_backup_integrity_restore_and_history(repo, settings, make_post, tmp_path):
    lead_id, *_ = add_lead(repo, make_post, "Ищу исполнителя для разработки Telegram-бота. Бюджет 45000 ₽. Пишите @buyer_db", source="telegram", source_label="Telegram")
    repo.add_event("test", "Первое событие", level="info")
    repo.add_event("test", "Ошибка для журнала", level="error")
    integrity = repo.integrity_check()
    assert integrity["ok"] is True and integrity["messages"] == ["ok"]

    backup_path = repo.backup()
    assert backup_path.exists() and backup_path.stat().st_size > 0
    assert any(b["name"] == backup_path.name for b in repo.list_backups())
    # Backup is a valid, standalone SQLite DB
    conn = sqlite3.connect(backup_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM leads").fetchone()[0] == 1
    finally:
        conn.close()

    # Mutate after backup: hide lead, add another lead, clear errors
    repo.set_status(lead_id, LeadStatus.HIDDEN)
    add_lead(repo, make_post, "Нужен парсер на Python. Бюджет 20000 ₽. Пишите @buyer_second", source="telegram", source_label="Telegram")
    assert repo.clear_error_log() >= 1
    assert repo.get_setting("config.min_score_to_show") is None
    save_config_overrides(repo, {"min_score_to_show": 25})

    # Restore backup: data returns, a safety backup is created, settings table restored
    info = repo.restore_backup(backup_path)
    assert info["posts"] == 1 and Path(info["safety_backup"]).exists()
    assert len(repo.query_view("all", min_show=0, best_min=0)) == 1
    assert repo.get_lead(lead_id).status == "new"
    assert repo.get_setting("config.min_score_to_show") is None  # settings table from backup
    assert repo.integrity_check()["ok"] is True

    # Invalid files are rejected and do not destroy current data
    bad = tmp_path / "bad.db"
    bad.write_bytes(b"not a sqlite database")
    with pytest.raises(ValueError):
        repo.restore_backup(bad)
    empty = tmp_path / "empty.db"
    sqlite3.connect(empty).close()
    with pytest.raises(ValueError):
        repo.restore_backup(empty)
    assert len(repo.query_view("all", min_show=0, best_min=0)) == 1

    # clear_history keeps leads, settings and events table gets a maintenance record
    add_lead(repo, make_post, "Нужен сайт на WordPress. Бюджет 30000 ₽. Пишите @buyer_web", source="telegram", source_label="Telegram")
    counts = repo.clear_history()
    assert counts["events"] >= 1 and counts["source_runs"] == 0
    assert len(repo.query_view("all", min_show=0, best_min=0)) == 2
    events = repo.list_events(10)
    assert len(events) == 1 and events[0]["kind"] == "maintenance" and events[0]["level"] == "info"

    # delete_archived + reset_all_data with backup
    repo.set_status(lead_id, LeadStatus.ARCHIVED)
    deleted = repo.delete_archived_leads()
    assert deleted == 1
    assert len(repo.query_view("all", min_show=0, best_min=0)) == 1
    safety = repo.reset_all_data(keep_settings=True)
    assert safety.exists()
    assert repo.query_view("all", min_show=0, best_min=0) == []
    assert repo.integrity_check()["ok"] is True


def test_old_v1_database_migrates(tmp_path):
    """A database created by v1 (without v2 columns) must upgrade without data loss."""
    db_path = tmp_path / "old.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE posts (id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT NOT NULL, source_label TEXT NOT NULL,
            external_id TEXT NOT NULL, url TEXT NOT NULL, canonical_url TEXT NOT NULL UNIQUE, content_hash TEXT NOT NULL,
            simhash TEXT NOT NULL DEFAULT '', title TEXT NOT NULL DEFAULT '', body TEXT NOT NULL DEFAULT '',
            author_name TEXT, author_username TEXT, author_url TEXT, community TEXT, published_at TEXT, fetched_at TEXT NOT NULL,
            detected_language TEXT, is_order_listing INTEGER NOT NULL DEFAULT 0, allow_external_ai INTEGER NOT NULL DEFAULT 1,
            raw_json TEXT NOT NULL DEFAULT '{}', processing_status TEXT NOT NULL DEFAULT 'pending', processing_error TEXT,
            created_at TEXT NOT NULL, UNIQUE(source, external_id));
        CREATE TABLE leads (id INTEGER PRIMARY KEY AUTOINCREMENT, post_id INTEGER NOT NULL UNIQUE REFERENCES posts(id) ON DELETE CASCADE,
            base_score REAL NOT NULL DEFAULT 0, score REAL NOT NULL DEFAULT 0, score_breakdown_json TEXT NOT NULL DEFAULT '{}',
            feedback_adjustment REAL NOT NULL DEFAULT 0, is_commercial INTEGER NOT NULL DEFAULT 0,
            service_category TEXT NOT NULL DEFAULT 'none', service_label TEXT NOT NULL DEFAULT '', task_summary TEXT NOT NULL DEFAULT '',
            intent_score REAL NOT NULL DEFAULT 0, specificity_score REAL NOT NULL DEFAULT 0, budget_stated INTEGER NOT NULL DEFAULT 0,
            budget_min REAL, budget_max REAL, budget_currency TEXT, budget_evidence TEXT, urgency TEXT NOT NULL DEFAULT 'unknown',
            urgency_score REAL NOT NULL DEFAULT 0, complexity TEXT NOT NULL DEFAULT 'medium', feasibility_score REAL NOT NULL DEFAULT 0,
            estimated_revenue_min REAL, estimated_revenue_max REAL, estimated_revenue_currency TEXT,
            recommended_service TEXT NOT NULL DEFAULT '', language TEXT NOT NULL DEFAULT 'other', facts_json TEXT NOT NULL DEFAULT '[]',
            assumptions_json TEXT NOT NULL DEFAULT '[]', red_flags_json TEXT NOT NULL DEFAULT '[]', reasoning TEXT NOT NULL DEFAULT '',
            analyzer TEXT NOT NULL DEFAULT 'heuristics', confidence REAL NOT NULL DEFAULT 0, contact_json TEXT NOT NULL DEFAULT '{}',
            status TEXT NOT NULL DEFAULT 'new', is_favorite INTEGER NOT NULL DEFAULT 0, discovered_at TEXT NOT NULL,
            updated_at TEXT NOT NULL, processed_at TEXT, archived_at TEXT, notified_at TEXT);
        CREATE TABLE replies (id INTEGER PRIMARY KEY AUTOINCREMENT, lead_id INTEGER NOT NULL UNIQUE REFERENCES leads(id) ON DELETE CASCADE,
            language TEXT NOT NULL DEFAULT 'ru', body TEXT NOT NULL, generator TEXT NOT NULL DEFAULT 'template',
            is_user_edited INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE feedback (id INTEGER PRIMARY KEY AUTOINCREMENT, lead_id INTEGER NOT NULL REFERENCES leads(id) ON DELETE CASCADE,
            kind TEXT NOT NULL, note TEXT NOT NULL DEFAULT '', weight REAL NOT NULL DEFAULT 0, created_at TEXT NOT NULL);
        CREATE TABLE feature_stats (feature TEXT PRIMARY KEY, good REAL NOT NULL DEFAULT 0, bad REAL NOT NULL DEFAULT 0, updated_at TEXT NOT NULL);
        CREATE TABLE source_runs (id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT NOT NULL,
            status TEXT NOT NULL, fetched INTEGER NOT NULL DEFAULT 0, new_posts INTEGER NOT NULL DEFAULT 0, new_leads INTEGER NOT NULL DEFAULT 0,
            duplicates INTEGER NOT NULL DEFAULT 0, errors INTEGER NOT NULL DEFAULT 0, message TEXT NOT NULL DEFAULT '', duration_ms INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE source_state (source TEXT PRIMARY KEY, last_run_at TEXT, last_status TEXT, last_error TEXT,
            last_fetched INTEGER NOT NULL DEFAULT 0, last_new_posts INTEGER NOT NULL DEFAULT 0, last_new_leads INTEGER NOT NULL DEFAULT 0,
            last_duplicates INTEGER NOT NULL DEFAULT 0, last_duration_ms INTEGER NOT NULL DEFAULT 0, last_message TEXT NOT NULL DEFAULT '', updated_at TEXT);
        CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE notifications (id INTEGER PRIMARY KEY AUTOINCREMENT, lead_id INTEGER, chat_id TEXT, status TEXT NOT NULL, error TEXT, sent_at TEXT NOT NULL);
        INSERT INTO posts (source, source_label, external_id, url, canonical_url, content_hash, fetched_at, created_at)
            VALUES ('fl_ru','FL.ru','1','https://fl.ru/1','https://fl.ru/1','hash','2026-12-21T10:00:00+00:00','2026-12-21T10:00:00+00:00');
        INSERT INTO leads (post_id, score, is_commercial, budget_stated, budget_min, budget_max, budget_currency,
            contact_json, discovered_at, updated_at)
            VALUES (1, 80, 1, 1, 500, 500, 'USD',
            '{"primary_method":"Написать на email: a@b.ru","methods":[{"kind":"email","label":"Email: a@b.ru","value":"a@b.ru","url":"mailto:a@b.ru"}]}',
            '2026-12-21T10:00:00+00:00','2026-12-21T10:00:00+00:00');
        """
    )
    conn.commit()
    conn.close()

    from bidloom.db import Database

    db = Database(db_path)
    with db.connect() as c:
        cols = {r["name"] for r in c.execute("PRAGMA table_info(leads)").fetchall()}
        assert {"lead_type", "country", "contact_status", "budget_rub_estimate", "direct_contact"} <= cols
        row = c.execute("SELECT lead_type, contact_status, budget_rub_estimate, direct_contact, language FROM leads WHERE id=1").fetchone()
        assert row["lead_type"] == "order" and row["contact_status"] == "email"
        # v4: no cross-currency conversion (USD stays None), FL.ru is a limited source (not direct).
        assert row["budget_rub_estimate"] is None
        assert row["direct_contact"] == 0
        assert c.execute("PRAGMA user_version").fetchone()[0] == 5
    card = db.get_lead(1)
    assert card is not None and card.lead_type == "order" and card.contact_status == "email"
    assert card.budget_rub_estimate is None and card.direct_contact is False
