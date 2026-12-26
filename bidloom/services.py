"""Small application-service helpers shared by the Streamlit UI and CLI."""

from __future__ import annotations

from typing import Any

from .ai.analyzer import HybridAnalyzer
from .ai.contacts import extract_contacts
from .ai.feedback import FeedbackLearner
from .ai.reply_generator import ReplyGenerator
from .ai.scorer import score_lead
from .config import Settings
from .db import Database
from .models import (
    BudgetInfo,
    Complexity,
    LeadAnalysis,
    LeadCard,
    LeadType,
    RawPost,
    ReplyDraft,
    ReplyStyle,
    ReplyVariant,
    RevenueEstimate,
    ServiceCategory,
    Urgency,
)
from .utils import utcnow


def card_to_raw_post(card: LeadCard) -> RawPost:
    return RawPost(
        source=card.source,
        source_label=card.source_label,
        external_id=card.external_id,
        url=card.url,
        title=card.title,
        body=card.body,
        published_at=card.published_at,
        fetched_at=card.fetched_at or utcnow(),
        author_name=card.author_name,
        author_username=card.author_username,
        author_url=card.author_url,
        community=card.community,
        language=card.detected_language,
        is_order_listing=card.is_order_listing,
        allow_external_ai=card.allow_external_ai,
    )


def card_to_analysis(card: LeadCard) -> LeadAnalysis:
    return LeadAnalysis(
        is_commercial_request=card.is_commercial,
        lead_type=LeadType(card.lead_type) if card.lead_type else LeadType.UNKNOWN,
        country=card.country,
        intent_score=card.intent_score,
        specificity_score=card.specificity_score,
        service_category=ServiceCategory(card.service_category),
        service_label=card.service_label,
        task_summary=card.task_summary,
        budget=BudgetInfo(
            stated=card.budget_stated,
            min=card.budget_min,
            max=card.budget_max,
            currency=card.budget_currency,
            evidence=card.budget_evidence,
        ),
        paid_signal=bool(card.budget_stated or card.is_order_listing),
        urgency=Urgency(card.urgency),
        urgency_score=card.urgency_score,
        complexity=Complexity(card.complexity),
        feasibility_score=card.feasibility_score,
        estimated_revenue=RevenueEstimate(
            min=card.estimated_revenue_min,
            max=card.estimated_revenue_max,
            currency=card.estimated_revenue_currency,
        ),
        recommended_service=card.recommended_service,
        language=card.language,
        facts=list(card.facts),
        assumptions=list(card.assumptions),
        red_flags=list(card.red_flags),
        reasoning=card.reasoning,
        analyzer=card.analyzer,
        confidence=card.confidence,
    )


def regenerate_reply(
    repo: Database,
    settings: Settings,
    lead_id: int,
    *,
    use_llm: bool = True,
    style: str = ReplyStyle.DETAILED.value,
    make_active: bool = True,
) -> ReplyDraft | None:
    """Generate a fresh draft for one style. Never sends anything.

    If make_active=True the generated variant also becomes the active draft in
    `replies`; otherwise only reply_variants is updated.
    """
    card = repo.get_lead(lead_id)
    if not card or not card.is_commercial:
        return None
    post = card_to_raw_post(card)
    analysis = card_to_analysis(card)
    generator = ReplyGenerator(settings)
    body, generator_name = generator.generate(post, analysis, use_llm=use_llm, style=style)
    if not body:
        return None
    language = "ru" if (analysis.language or "").lower().startswith("ru") else "en"
    if not make_active:
        repo.save_reply_variants(
            lead_id,
            [ReplyVariant(lead_id=lead_id, style=style, language=language, body=body, generator=generator_name)],
        )
        return repo.get_reply(lead_id)
    return repo.save_reply(lead_id, language, body, generator_name, style=style, is_user_edited=False)


def prepare_reply_variants(
    repo: Database,
    settings: Settings,
    lead_id: int,
    *,
    use_llm: bool = True,
    overwrite: bool = False,
) -> list[ReplyVariant]:
    """Generate all four reply styles and make the detailed one the active draft."""
    card = repo.get_lead(lead_id)
    if not card or not card.is_commercial:
        return []
    post = card_to_raw_post(card)
    analysis = card_to_analysis(card)
    generator = ReplyGenerator(settings)
    variants_map = generator.generate_variants(post, analysis, use_llm=use_llm)
    language = "ru" if (analysis.language or "").lower().startswith("ru") else "en"
    variants = [
        ReplyVariant(lead_id=lead_id, style=style, language=language, body=body, generator=gen)
        for style, (body, gen) in variants_map.items()
        if body
    ]
    if not variants:
        return []
    repo.save_reply_variants(lead_id, variants, only_if_absent=not overwrite)
    active = next((v for v in variants if v.style == ReplyStyle.DETAILED.value), variants[0])
    existing = repo.get_reply(lead_id)
    if existing is None or not existing.is_user_edited:
        repo.save_reply(lead_id, active.language, active.body, active.generator, style=active.style, is_user_edited=False)
    return repo.get_reply_variants(lead_id)


def reanalyze_all(repo: Database, settings: Settings, *, use_llm: bool = False) -> dict[str, Any]:
    """Re-run analysis/scoring for all stored posts, preserving user state.

    Useful after upgrading rules/schema. Existing status, favorites, replies,
    feedback and notification marks are preserved (save_lead updates analysis
    fields only). New commercial leads without any draft get reply variants.
    """
    effective = settings.model_copy(update={"llm_enabled": bool(use_llm and settings.llm_enabled)})
    analyzer = HybridAnalyzer(effective)
    analyzer.reset_run_budget()
    learner = FeedbackLearner(
        repo, min_samples=effective.feedback_min_feature_samples,
        max_adjustment=effective.feedback_max_adjustment, enabled=effective.feedback_learning_enabled,
    )
    with repo.connect() as conn:
        post_ids = [int(r["id"]) for r in conn.execute("SELECT id FROM posts ORDER BY id").fetchall()]
    counts = {"total": len(post_ids), "analyzed": 0, "commercial": 0, "errors": 0, "drafts": 0}
    for post_id in post_ids:
        raw = repo.post_to_raw(post_id)
        if raw is None:
            continue
        try:
            contact = extract_contacts(raw)
            analysis = analyzer.analyze(raw, contact)
            adjustment = learner.adjustment_for_post(raw, analysis)
            breakdown = score_lead(raw, analysis, contact, adjustment=adjustment)
            lead_id = repo.save_lead(post_id, analysis, breakdown, contact)
            if (
                analysis.is_commercial_request and analysis.lead_type == LeadType.ORDER
                and breakdown.total >= effective.min_score_for_reply and analysis.feasibility_score >= 0.35
                and not repo.get_reply_variants(lead_id) and repo.get_reply(lead_id) is None
            ):
                variants = prepare_reply_variants(repo, effective, lead_id, use_llm=False, overwrite=False)
                counts["drafts"] += 1 if variants else 0
            repo.mark_post_processed(post_id)
            counts["analyzed"] += 1
            if analysis.is_commercial_request:
                counts["commercial"] += 1
        except Exception as exc:  # keep going, record error for this post
            counts["errors"] += 1
            repo.mark_post_processed(post_id, error=f"{type(exc).__name__}: {exc}")
    repo.add_event(
        "maintenance",
        f"Повторный анализ публикаций: обработано {counts['analyzed']} из {counts['total']}, коммерческих заказов {counts['commercial']}, ошибок {counts['errors']}.",
        level="info" if counts["errors"] == 0 else "warning",
        meta=counts,
    )
    return counts
