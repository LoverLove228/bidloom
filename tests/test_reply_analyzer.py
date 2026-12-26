from __future__ import annotations

import json

from bidloom.ai.analyzer import HybridAnalyzer, LLMAnalysisOutput
from bidloom.ai.contacts import extract_contacts
from bidloom.ai.heuristics import analyze_heuristics
from bidloom.ai.qwen import QwenError, parse_json_object
from bidloom.ai.reply_generator import ReplyGenerator


class FakeClient:
    model = "qwen-test"
    is_available = True

    def __init__(self, *, text="", payload=None, fail=False, fail_times=None):
        self.text = text
        self.payload = payload or {}
        self.fail = fail
        self.fail_times = fail_times
        self.calls = 0
        self.messages = []

    def chat(self, messages, *, max_tokens=1400, temperature=None):
        self.calls += 1
        self.messages.append(messages)
        if self.fail or (self.fail_times is not None and self.calls <= self.fail_times):
            raise QwenError("fake LLM unavailable")
        return self.text

    def chat_json(self, messages, *, max_tokens=1400):
        self.calls += 1
        self.messages.append(messages)
        if self.fail or (self.fail_times is not None and self.calls <= self.fail_times):
            raise QwenError("fake LLM unavailable")
        return self.payload


def llm_payload(**overrides):
    data = {
        "is_commercial_request": True,
        "intent_score": 0.82,
        "specificity_score": 0.7,
        "service_category": "telegram_bot",
        "task_summary": "Нужно настроить автоматическую передачу заявок с сайта в Telegram и таблицу.",
        "urgency": "medium",
        "complexity": "low",
        "feasibility_score": 0.9,
        "reasoning": "Заказчик описывает реальный процесс и спрашивает стоимость.",
        "red_flags": [],
        "assumptions": ["Сроки и бюджет не указаны."],
        "confidence": 0.84,
        "language": "ru",
        # Extra fields must be ignored; the LLM cannot set budgets, contacts, etc.
        "budget": {"stated": True, "min": 999999, "max": 999999, "currency": "USD"},
        "contact": {"primary_method": "@fake_llm_contact"},
    }
    data.update(overrides)
    return data


CONTEXT_POST = "У нас небольшой сервис. Хотим, чтобы заявки с сайта сами попадали в таблицу, а менеджер получал уведомление в Telegram. Сейчас всё переносим руками. Сколько это может стоить?"


def test_qwen_json_parser_handles_code_fences_and_think():
    raw = '<think>plan</think>\n```json\n{"a": 1}\n```'
    assert parse_json_object(raw) == {"a": 1}
    assert parse_json_object('blah {"b": 2} trailing') == {"b": 2}


def test_hybrid_analyzer_uses_llm_for_contextual_post(make_post, settings):
    post = make_post(CONTEXT_POST, source="fl_ru", source_label="FL.ru")
    heuristic = analyze_heuristics(post, extract_contacts(post))
    # The deterministic layer is cautious without a direct phrase / platform flag.
    assert heuristic.is_commercial_request is False
    assert heuristic.llm_candidate is True

    client = FakeClient(payload=llm_payload())
    analyzer = HybridAnalyzer(settings.model_copy(update={"llm_enabled": True, "llm_max_calls_per_run": 5}), client)
    analyzer.reset_run_budget()
    result = analyzer.analyze(post, extract_contacts(post))

    assert client.calls == 1
    assert result.analyzer == "qwen:qwen-test"
    assert result.is_commercial_request is True
    assert result.intent_score == 0.82
    assert result.service_category.value == "telegram_bot"
    assert result.budget.stated is False  # budget from LLM JSON is ignored
    assert result.budget.min is None and result.budget.max is None
    assert "fake_llm_contact" not in result.recommended_service
    assert result.task_summary.startswith("Нужно настроить")
    assert any("Потенциальный доход" in s for s in result.assumptions)


def test_hybrid_analyzer_keeps_deterministic_budget_and_category(make_post, settings):
    text = "Ищу исполнителя для разработки Telegram-бота с оплатой. Бюджет: 45 000 ₽. Пишите @buyer_demo"
    post = make_post(text, source="fl_ru", source_label="FL.ru")
    client = FakeClient(payload=llm_payload(service_category="inexistent", intent_score=0.95))
    analyzer = HybridAnalyzer(settings.model_copy(update={"llm_enabled": True}), client)
    analyzer.reset_run_budget()
    # Invalid enum from LLM -> validation error -> safe heuristic fallback, no budget corruption.
    result = analyzer.analyze(post, extract_contacts(post))
    assert result.analyzer == "heuristics-fallback"
    assert result.budget.stated and result.budget.min == 45000 and result.budget.currency == "RUB"

    # If LLM returns a different category, deterministic budget is still preserved.
    client2 = FakeClient(payload=llm_payload(service_category="ai_agent"))
    analyzer2 = HybridAnalyzer(settings.model_copy(update={"llm_enabled": True}), client2)
    analyzer2.reset_run_budget()
    result2 = analyzer2.analyze(post, extract_contacts(post))
    assert result2.analyzer == "qwen:qwen-test"
    assert result2.service_category.value == "ai_agent"
    assert result2.budget.min == 45000 and result2.budget.currency == "RUB"


def test_hybrid_analyzer_safety_veto_prevents_llm_whitelisting_seller(make_post, settings):
    post = make_post("Ищу заказы на разработку ботов. Делаю сайты, ботов, скрипты. Портфолио: example.com")
    contact = extract_contacts(post)
    heuristic = analyze_heuristics(post, contact)
    analyzer = HybridAnalyzer(settings.model_copy(update={"llm_enabled": True, "llm_force_all_candidates": True}), FakeClient(payload=llm_payload()))
    merged = analyzer._merge(post, heuristic, LLMAnalysisOutput.model_validate(llm_payload()))
    assert merged.is_commercial_request is False
    assert merged.intent_score <= 0.1
    assert merged.feasibility_score <= 0.2
    assert any("защита" in f.lower() for f in merged.red_flags)


def test_hybrid_analyzer_respects_call_budget_and_skips_external_ai(make_post, settings):
    p1 = make_post(CONTEXT_POST, source="fl_ru", source_label="FL.ru")
    p2 = make_post(CONTEXT_POST + " Вариант 2.", source="fl_ru", source_label="FL.ru")
    p3 = make_post(CONTEXT_POST + " Вариант 3.", source="fl_ru", source_label="FL.ru", allow_external_ai=False)
    client = FakeClient(payload=llm_payload())
    analyzer = HybridAnalyzer(settings.model_copy(update={"llm_enabled": True, "llm_max_calls_per_run": 1}), client)
    analyzer.reset_run_budget()
    a1 = analyzer.analyze(p1, extract_contacts(p1))
    a2 = analyzer.analyze(p2, extract_contacts(p2))
    a3 = analyzer.analyze(p3, extract_contacts(p3))
    assert a1.analyzer.startswith("qwen")
    assert a2.analyzer == "heuristics"
    assert a3.analyzer == "heuristics"
    assert client.calls == 1
    assert analyzer.llm_calls == 1


def test_hybrid_analyzer_falls_back_after_failures(make_post, settings):
    post = make_post(CONTEXT_POST, source="fl_ru", source_label="FL.ru")
    client = FakeClient(fail=True)
    analyzer = HybridAnalyzer(settings.model_copy(update={"llm_enabled": True, "llm_max_calls_per_run": 10}), client)
    analyzer.reset_run_budget()
    result = analyzer.analyze(post, extract_contacts(post))
    assert result.analyzer == "heuristics-fallback"
    assert result.is_commercial_request is False
    assert any("Qwen-анализ не был применён" in s for s in result.assumptions)
    # A second failure disables LLM calls for the rest of the run.
    analyzer.analyze(post, extract_contacts(post))
    analyzer.analyze(post, extract_contacts(post))
    assert client.calls == 2
    assert analyzer.fallbacks == 2


def test_reply_templates_ru_and_en(make_post, settings):
    ru_post = make_post("Ищу исполнителя для разработки Telegram-бота. Бюджет: 45 000 ₽. Нужно принимать заказы и отправлять их в Google Sheets.")
    ru_analysis = analyze_heuristics(ru_post, extract_contacts(ru_post))
    gen = ReplyGenerator(settings, FakeClient())
    body, generator = gen.generate(ru_post, ru_analysis, use_llm=False)
    assert generator == "template"
    assert body.startswith("Здравствуйте!")
    assert "Telegram-бота" in body
    assert "ориентир по бюджету" not in body  # budget is stated, don't ask for it
    for forbidden in ("лет опыта", "портфолио", "гарантирую", "— "):
        assert forbidden not in body.lower()

    no_budget = make_post("Нужен Telegram-бот для магазина. Кто может сделать?")
    a2 = analyze_heuristics(no_budget, extract_contacts(no_budget))
    body2, _ = gen.generate(no_budget, a2, use_llm=False)
    assert "ориентир по бюджету" in body2

    en_post = make_post("Looking for someone to build a Telegram bot for my shop. Willing to pay $500. DM me if you can help.")
    en_analysis = analyze_heuristics(en_post, extract_contacts(en_post))
    assert en_analysis.language == "en"
    en_body, en_gen = gen.generate(en_post, en_analysis, use_llm=False)
    assert en_gen == "template" and en_body.startswith("Hi!")
    assert "Telegram bot" in en_body
    assert "target budget" not in en_body
    assert "years of experience" not in en_body.lower()

    en_no_budget = make_post("Need a Python script that parses public listings into CSV. Please message me.")
    a3 = analyze_heuristics(en_no_budget, extract_contacts(en_no_budget))
    en_body2, _ = gen.generate(en_no_budget, a3, use_llm=False)
    assert "target budget" in en_body2
    assert "Python" in en_body2


def test_reply_signature_uses_only_configured_identity(make_post, settings):
    post = make_post("Ищу исполнителя для разработки Telegram-бота с оплатой. Бюджет 30 000 ₽.")
    analysis = analyze_heuristics(post, extract_contacts(post))
    configured = settings.model_copy(update={"user_display_name": "Алекс", "user_telegram": "alex_dev", "user_email": "", "user_portfolio_url": ""})
    body, _ = ReplyGenerator(configured, FakeClient()).generate(post, analysis, use_llm=False)
    assert body.rstrip().endswith("— Алекс, @alex_dev")
    plain, _ = ReplyGenerator(settings, FakeClient()).generate(post, analysis, use_llm=False)
    assert "— " not in plain


def test_reply_generator_qwen_success_and_validation_fallback(make_post, settings):
    post = make_post("Ищу исполнителя для разработки Telegram-бота. Бюджет: 45 000 ₽. Нужно принимать заказы.")
    analysis = analyze_heuristics(post, extract_contacts(post))

    good = FakeClient(text="Здравствуйте! Соберу бота: сценарий заказов, приём оплаты и уведомления. Уточните, какие товары и нужна ли админка?")
    body, generator = ReplyGenerator(settings, good).generate(post, analysis)
    assert generator == "qwen:qwen-test"
    assert body.startswith("Здравствуйте!")
    assert good.calls == 1

    claims = FakeClient(text="Здравствуйте! У меня 10 years of experience and my portfolio is great. Сделаю бота.")
    body2, generator2 = ReplyGenerator(settings, claims).generate(post, analysis)
    assert generator2 == "template"
    assert "years of experience" not in body2.lower()

    failing = FakeClient(fail=True)
    gen = ReplyGenerator(settings, failing)
    body3, generator3 = gen.generate(post, analysis)
    assert generator3 == "template" and body3.startswith("Здравствуйте!")
    assert gen.last_error and "fake LLM unavailable" in gen.last_error


def test_reply_generator_skips_non_commercial(make_post, settings):
    post = make_post("What is the best Telegram bot framework? Thoughts?")
    analysis = analyze_heuristics(post, extract_contacts(post))
    body, generator = ReplyGenerator(settings, FakeClient()).generate(post, analysis)
    assert (body, generator) == ("", "skipped")
