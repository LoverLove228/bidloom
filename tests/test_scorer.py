from __future__ import annotations

from datetime import timedelta

from bidloom.ai.contacts import extract_contacts
from bidloom.ai.heuristics import analyze_heuristics
from bidloom.ai.scorer import WEIGHTS, freshness_component, score_lead
from bidloom.utils import utcnow


def test_weights_sum_to_100():
    assert sum(WEIGHTS.values()) == 100.0


def test_score_bounds_and_breakdown(make_post):
    text = "Ищу исполнителя для разработки Telegram-бота. Бюджет: 45 000 ₽. Срочно! Пишите @buyer_demo"
    post = make_post(text)
    contact = extract_contacts(post)
    analysis = analyze_heuristics(post, contact)
    now = utcnow()
    b = score_lead(post, analysis, contact, now=now)
    assert 0 <= b.total <= 100
    assert b.base_total == round(
        b.intent + b.specificity + b.budget + b.freshness + b.contactability
        + b.competition + b.feasibility + b.deal_probability,
        2,
    )
    assert b.base_total <= 100.0
    assert b.total == round(b.base_total + b.feedback_adjustment - b.penalty, 2)
    assert b.budget == 12.0
    assert b.freshness == 12.0
    assert b.contactability == 16.0
    assert b.competition == 8.0
    assert b.feasibility == round(8.0 * analysis.feasibility_score, 2)
    assert b.deal_probability > 0
    assert len(b.explanations) >= 8


def test_hot_lead_scores_higher_than_cold_lead(make_post):
    now = utcnow()
    hot_post = make_post("Ищу исполнителя для разработки Telegram-бота с оплатой. Бюджет: 80 000 ₽. Срочно, сегодня. Пишите @buyer_demo", published_at=now)
    cold_post = make_post(
        "Может кто подскажет, нужен бот для магазина, бюджет обсуждаем, пишите в обсуждении.",
        published_at=now - timedelta(days=60),
    )
    hot_contact = extract_contacts(hot_post)
    cold_contact = extract_contacts(cold_post)
    hot_a = analyze_heuristics(hot_post, hot_contact)
    cold_a = analyze_heuristics(cold_post, cold_contact)
    hot = score_lead(hot_post, hot_a, hot_contact, now=now)
    cold = score_lead(cold_post, cold_a, cold_contact, now=now)
    assert hot.total > cold.total + 20


def test_non_commercial_score_is_capped(make_post):
    post = make_post("What is the best framework for Telegram bots in 2026? Thoughts?")
    contact = extract_contacts(post)
    analysis = analyze_heuristics(post, contact)
    assert analysis.is_commercial_request is False
    b = score_lead(post, analysis, contact)
    assert b.total <= 35.0


def test_low_budget_reduces_score(make_post):
    now = utcnow()
    cheap = make_post("Нужен Telegram-бот для магазина. Бюджет: 220 ₽. Кто может сделать?")
    normal = make_post("Нужен Telegram-бот для магазина. Бюджет: 30 000 ₽. Кто может сделать?")
    b_cheap = score_lead(cheap, analyze_heuristics(cheap, extract_contacts(cheap)), extract_contacts(cheap), now=now)
    b_normal = score_lead(normal, analyze_heuristics(normal, extract_contacts(normal)), extract_contacts(normal), now=now)
    assert b_normal.total > b_cheap.total
    assert any("низкий бюджет" in e for e in b_cheap.explanations)


def test_feedback_adjustment_changes_total(make_post):
    post = make_post("Ищу исполнителя для разработки Telegram-бота. Бюджет: 30 000 ₽. Пишите @buyer_demo")
    contact = extract_contacts(post)
    analysis = analyze_heuristics(post, contact)
    base = score_lead(post, analysis, contact, adjustment=0.0)
    boosted = score_lead(post, analysis, contact, adjustment=8.0)
    lowered = score_lead(post, analysis, contact, adjustment=-8.0)
    assert boosted.total == min(100.0, round(base.base_total + 8.0 - base.penalty, 2))
    assert abs((boosted.total - base.total) - 8.0) < 0.02
    assert lowered.total < base.total - 7


def test_freshness_component_ordering():
    now = utcnow()
    values = [
        freshness_component(now, now=now)[0],
        freshness_component(now - timedelta(hours=40), now=now)[0],
        freshness_component(now - timedelta(days=5), now=now)[0],
        freshness_component(now - timedelta(days=20), now=now)[0],
        freshness_component(now - timedelta(days=120), now=now)[0],
        freshness_component(None, now=now)[0],
    ]
    assert values[0] > values[1] > values[2] > values[3] > values[4]
    assert 0 < values[5] < values[0]


def test_prohibited_request_is_penalized(make_post):
    post = make_post("Нужен скрипт для обхода капчи. Бюджет 20 000 ₽. Срочно. Пишите @buyer_demo")
    contact = extract_contacts(post)
    analysis = analyze_heuristics(post, contact)
    b = score_lead(post, analysis, contact)
    assert analysis.is_commercial_request is False
    assert b.total <= 35
    assert b.penalty >= 20
    assert any("недопустимая задача" in e for e in b.explanations)
