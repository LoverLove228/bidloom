"""Deterministic 0–100 lead scoring (v4).

Weights (sum = 100):
  buyer intent 22, specificity 16, budget 12, freshness 12,
  direct contact 16, no competition 8, task feasibility 8,
  estimated deal probability 6.
A bounded local feedback adjustment is applied on top; penalties can reduce
the score. Facts and assumptions from the analysis are never mixed.
"""

from __future__ import annotations

from datetime import datetime

from ..contact_policy import evaluate_contact
from ..models import ContactInfo, LeadAnalysis, RawPost, ScoreBreakdown
from ..source_policy import source_info
from ..utils import ensure_utc, format_budget, is_supported_currency, utcnow

WEIGHTS = {
    "intent": 22.0,
    "specificity": 16.0,
    "budget": 12.0,
    "freshness": 12.0,
    "contactability": 16.0,
    "competition": 8.0,
    "feasibility": 8.0,
    "deal_probability": 6.0,
}

# Contactability by direct-contact priority (see contact_policy.evaluate_contact).
_CONTACT_PRIORITY_RATIO = {1: 1.0, 2: 0.95, 3: 0.90, 4: 0.85, 5: 0.80, 6: 0.78}


def freshness_component(published_at: datetime | None, *, now: datetime | None = None) -> tuple[float, str]:
    """Freshness in 0..1. Unknown publication date is treated as uncertain."""
    now = ensure_utc(now) or utcnow()
    if published_at is None:
        return 0.55, "дата публикации не указана (умеренная оценка)"
    published = ensure_utc(published_at)
    assert published is not None
    age_hours = max(0.0, (now - published).total_seconds() / 3600.0)
    if age_hours <= 24:
        return 1.0, "менее 24 часов"
    if age_hours <= 72:
        return 0.85, "1–3 дня"
    if age_hours <= 24 * 7:
        return 0.65, "до 7 дней"
    if age_hours <= 24 * 14:
        return 0.45, "до 14 дней"
    if age_hours <= 24 * 30:
        return 0.25, "до 30 дней"
    if age_hours <= 24 * 90:
        return 0.10, "до 90 дней"
    return 0.03, "старше 90 дней"


def _age_label(published_at: datetime | None, now: datetime) -> str:
    if published_at is None:
        return ""
    published = ensure_utc(published_at)
    assert published is not None
    delta = now - published
    seconds = max(0, int(delta.total_seconds()))
    if seconds < 3600:
        return f"{max(1, seconds // 60)} мин назад"
    if seconds < 86400:
        return f"{seconds // 3600} ч назад"
    return f"{seconds // 86400} дн назад"


def score_lead(
    post: RawPost,
    analysis: LeadAnalysis,
    contact: ContactInfo,
    *,
    adjustment: float = 0.0,
    now: datetime | None = None,
    require_paid_signal_for_bonus: bool = True,
) -> ScoreBreakdown:
    now = ensure_utc(now) or utcnow()
    explanations: list[str] = []

    intent_pts = WEIGHTS["intent"] * analysis.intent_score
    explanations.append(f"Намерение купить услугу: {analysis.intent_score:.2f} × {WEIGHTS['intent']:.0f} = {intent_pts:.1f}")

    spec_pts = WEIGHTS["specificity"] * analysis.specificity_score
    explanations.append(f"Конкретность задачи: {analysis.specificity_score:.2f} × {WEIGHTS['specificity']:.0f} = {spec_pts:.1f}")

    low_budget = False
    budget_ratio = 0.0
    if analysis.budget.stated and not is_supported_currency(analysis.budget.currency):
        budget_ratio = 0.0
        budget_note = (
            f"валюта {analysis.budget.currency or 'не определена'} не поддерживается "
            "(только RUB/USD, без пересчёта)"
        )
    elif analysis.budget.stated and (analysis.budget.min is not None or analysis.budget.max is not None):
        budget_limit = analysis.budget.max if analysis.budget.max is not None else analysis.budget.min
        currency = (analysis.budget.currency or "").upper()
        viable_min = {"RUB": 1500.0, "USD": 25.0}.get(currency, 25.0)
        if budget_limit is not None and budget_limit < viable_min:
            budget_ratio = 0.45
            low_budget = True
            budget_note = (
                f"бюджет указан явно ({format_budget(analysis.budget.min, analysis.budget.max, analysis.budget.currency)}), "
                "но он очень низкий для рыночной задачи"
            )
        else:
            budget_ratio = 1.0
            budget_note = f"бюджет указан явно ({format_budget(analysis.budget.min, analysis.budget.max, analysis.budget.currency)})"
    elif analysis.budget.stated:
        # A stated budget without an amount cannot be scored as a known budget.
        budget_ratio = 0.35
        budget_note = "бюджет заявлен, но сумма/валюта не распознаны"
    elif analysis.paid_signal and (analysis.is_commercial_request or not require_paid_signal_for_bonus):
        budget_ratio = 0.62
        budget_note = "есть признаки оплаты, точная сумма не указана"
    elif analysis.is_commercial_request:
        budget_ratio = 0.22
        budget_note = "бюджет не указан и оплата прямо не подтверждена"
    else:
        budget_ratio = 0.0
        budget_note = "нет коммерческого предложения оплаты"
    budget_pts = WEIGHTS["budget"] * budget_ratio
    explanations.append(f"Бюджет: {budget_note} → {budget_pts:.1f}")

    fresh_ratio, fresh_note = freshness_component(post.published_at, now=now)
    fresh_pts = WEIGHTS["freshness"] * fresh_ratio
    age = _age_label(post.published_at, now)
    age_suffix = f", опубликовано {age}" if age else ""
    explanations.append(f"Свежесть: {fresh_note}{age_suffix} → {fresh_pts:.1f}")

    # Direct contact strictness: a limited marketplace (bids/ratings) or a post
    # without a real way to reach the author gets no direct-contact credit.
    access = evaluate_contact(post.source, contact)
    contact_ratio = _CONTACT_PRIORITY_RATIO.get(access.priority, 0.0) if access.direct_contact else 0.0
    contact_pts = WEIGHTS["contactability"] * contact_ratio
    explanations.append(f"Прямой контакт: {access.method} ({contact_ratio:.2f}) → {contact_pts:.1f}")

    info = source_info(post.source)
    competition_ratio = 1.0 if info.get("main") and not info.get("rating_required") else 0.0
    competition_pts = WEIGHTS["competition"] * competition_ratio
    explanations.append(
        "Отсутствие конкуренции/рейтинга: "
        + ("да, прямой источник" if competition_ratio else "нет: биржа/ставки/рейтинг или неизвестный источник")
        + f" → {competition_pts:.1f}"
    )

    feas_pts = WEIGHTS["feasibility"] * analysis.feasibility_score
    explanations.append(f"Выполнимость: {analysis.feasibility_score:.2f} × {WEIGHTS['feasibility']:.0f} = {feas_pts:.1f}")

    # Estimated probability that the lead turns into a paid deal. This is an
    # explicit heuristic signal, not a promise or a fact.
    deal_probability = max(0.0, min(
        1.0,
        0.42 * analysis.intent_score
        + 0.20 * analysis.specificity_score
        + 0.18 * budget_ratio
        + 0.20 * contact_ratio,
    ))
    if not analysis.is_commercial_request:
        deal_probability = min(deal_probability, 0.1)
    deal_pts = WEIGHTS["deal_probability"] * deal_probability
    explanations.append(f"Вероятность сделки (оценка): {deal_probability:.2f} × {WEIGHTS['deal_probability']:.0f} = {deal_pts:.1f}")

    base_total = round(
        intent_pts + spec_pts + budget_pts + fresh_pts + contact_pts
        + competition_pts + feas_pts + deal_pts,
        2,
    )

    # Explicit penalties for red flags that should not be rewarded.
    flags_text = " ".join(analysis.red_flags).lower()
    penalty = 0.0
    penalties: list[str] = []
    if "недопустимых действий" in flags_text or "не следует выполнять" in flags_text:
        penalty += 20.0
        penalties.append("недопустимая задача −20")
    if "неоплачиваемой работы" in flags_text or "неоплачиваемая основа" in flags_text:
        penalty += 15.0
        penalties.append("неоплачиваемая основа −15")
    if low_budget:
        penalty += 3.0
        penalties.append("слишком низкий бюджет −3")
    if not (post.title or post.body or "").strip() or len(post.full_text.strip()) < 25:
        penalty += 3.0
        penalties.append("слишком короткий текст −3")
    if not contact.has_direct_contact and contact.reply_url is None:
        penalty += 2.0
        penalties.append("нет способа связи −2")

    adjustment = round(max(-15.0, min(15.0, float(adjustment or 0.0))), 2)
    raw_total = base_total + adjustment - penalty
    total = max(0.0, min(100.0, raw_total))
    if not analysis.is_commercial_request:
        total = min(total, 35.0)
        explanations.append("Публикация не является коммерческим запросом — оценка ограничена 35 баллами.")

    if abs(adjustment) >= 0.005:
        explanations.append(f"Локальная корректировка по вашей обратной связи: {adjustment:+.1f}")
    if penalties:
        explanations.append("Штрафы: " + ", ".join(penalties))

    return ScoreBreakdown(
        intent=round(intent_pts, 2),
        specificity=round(spec_pts, 2),
        budget=round(budget_pts, 2),
        freshness=round(fresh_pts, 2),
        contactability=round(contact_pts, 2),
        competition=round(competition_pts, 2),
        feasibility=round(feas_pts, 2),
        deal_probability=round(deal_pts, 2),
        feedback_adjustment=adjustment,
        penalty=round(penalty, 2),
        base_total=base_total,
        total=round(total, 2),
        explanations=explanations,
    )


def score_without_post(analysis: LeadAnalysis, contact: ContactInfo, *, now: datetime | None = None) -> ScoreBreakdown:
    """Convenience for UI/tests: score a synthetic post built from the analysis."""
    post = RawPost(
        source="manual",
        source_label="Manual",
        external_id="manual",
        url="https://example.invalid/manual",
        title="",
        body=analysis.task_summary or "x" * 30,
    )
    return score_lead(post, analysis, contact, now=now)
