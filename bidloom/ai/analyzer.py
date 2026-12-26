"""Hybrid analyzer: deterministic heuristics + optional Qwen refinement."""

from __future__ import annotations

import logging
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from ..config import Settings
from ..models import (
    LEAD_TYPE_LABELS,
    SERVICE_LABELS,
    BudgetInfo,
    Complexity,
    ContactInfo,
    LeadAnalysis,
    LeadType,
    RawPost,
    ServiceCategory,
    Urgency,
)
from ..utils import truncate
from .heuristics import analyze_heuristics, estimate_revenue
from .prompts import build_analysis_messages
from .qwen import QwenClient, QwenError

logger = logging.getLogger(__name__)

_URGENCY_SCORES = {
    Urgency.HIGH: 0.9,
    Urgency.MEDIUM: 0.55,
    Urgency.LOW: 0.1,
    Urgency.UNKNOWN: 0.25,
}


class LLMAnalysisOutput(BaseModel):
    is_commercial_request: bool = False
    lead_type: LeadType = LeadType.UNKNOWN
    intent_score: float = 0.0
    specificity_score: float = 0.0
    service_category: ServiceCategory = ServiceCategory.OTHER
    task_summary: str = ""
    urgency: Urgency = Urgency.UNKNOWN
    complexity: Complexity = Complexity.MEDIUM
    feasibility_score: float = 0.0
    reasoning: str = ""
    red_flags: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    confidence: float = 0.5
    language: str | None = None

    @field_validator("intent_score", "specificity_score", "feasibility_score", "confidence")
    @classmethod
    def _clamp(cls, value: float) -> float:
        return max(0.0, min(1.0, float(value)))

    @field_validator("red_flags", "assumptions", mode="before")
    @classmethod
    def _coerce_list(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return [str(v) for v in value if v is not None]
        return []


def _dedupe(items: list[str], limit: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = truncate(str(item).strip(), 240)
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
        if len(out) >= limit:
            break
    return out


class HybridAnalyzer:
    """Runs heuristics always; refines likely candidates with Qwen if enabled."""

    def __init__(self, settings: Settings, client: QwenClient | None = None):
        self.settings = settings
        self.client = client or QwenClient.from_settings(settings)
        self.calls_used = 0
        self.llm_calls = 0
        self.fallbacks = 0
        self.last_error: str | None = None
        self._consecutive_failures = 0
        self._run_id = 0

    def reset_run_budget(self) -> None:
        self.calls_used = 0
        self.llm_calls = 0
        self.fallbacks = 0
        self.last_error = None
        self._consecutive_failures = 0
        self._run_id += 1

    def _can_call_llm(self, post: RawPost, heuristic: LeadAnalysis, allow_llm: bool) -> bool:
        if not allow_llm or not self.client.is_available:
            return False
        if not post.allow_external_ai:
            return False
        if not heuristic.llm_candidate and not self.settings.llm_force_all_candidates:
            return False
        if self._consecutive_failures >= 2:
            return False
        return self.calls_used < max(0, int(self.settings.llm_max_calls_per_run))

    def analyze(self, post: RawPost, contact: ContactInfo | None = None, *, allow_llm: bool = True) -> LeadAnalysis:
        contact = contact or ContactInfo()
        heuristic = analyze_heuristics(post, contact)
        if not self._can_call_llm(post, heuristic, allow_llm):
            return heuristic

        self.calls_used += 1
        self.llm_calls += 1
        messages = build_analysis_messages(
            post.full_text,
            source=post.source,
            source_label=post.source_label,
            is_order_listing=post.is_order_listing,
            heuristic_hint=(
                f"is_commercial={heuristic.is_commercial_request}, lead_type={heuristic.lead_type.value}, "
                f"intent={heuristic.intent_score}, category={heuristic.service_category.value}, "
                f"fit={heuristic.feasibility_score}, budget_stated={heuristic.budget.stated}"
            ),
        )
        try:
            raw = self.client.chat_json(messages, max_tokens=1400)
            output = LLMAnalysisOutput.model_validate(raw)
        except (QwenError, ValueError) as exc:
            self._consecutive_failures += 1
            self.fallbacks += 1
            self.last_error = truncate(str(exc), 300)
            logger.warning("Qwen analysis failed, using heuristic fallback: %s", self.last_error)
            heuristic.analyzer = "heuristics-fallback"
            heuristic.assumptions = _dedupe(
                heuristic.assumptions
                + ["Qwen-анализ не был применён (сервис недоступен или вернул некорректный ответ); использован локальный эвристический анализ."],
                7,
            )
            heuristic.llm_candidate = False
            return heuristic

        self._consecutive_failures = 0
        return self._merge(post, heuristic, output)

    def _merge(self, post: RawPost, heuristic: LeadAnalysis, out: LLMAnalysisOutput) -> LeadAnalysis:
        # Hard safety veto: an LLM cannot turn an explicit service offer or a
        # prohibited/unpaid request into a commercial lead.
        hard_non_order_types = {
            LeadType.AD, LeadType.SPAM, LeadType.FREE_HELP, LeadType.SELLER_OFFER,
            LeadType.CLOSED, LeadType.VACANCY, LeadType.COLLABORATION,
        }
        safety_veto = heuristic.lead_type in hard_non_order_types or any(
            marker in heuristic.reasoning
            for marker in ("предлагает услуги", "рекламная статья", "неоплачиваемой основе", "задача выглядит недопустимой")
        )
        listing = post.is_order_listing

        if safety_veto:
            lead_type = heuristic.lead_type
            commercial = False
            intent = min(heuristic.intent_score, out.intent_score, 0.35 if lead_type in {LeadType.VACANCY, LeadType.COLLABORATION} else 0.1)
        elif listing:
            lead_type = LeadType.ORDER
            commercial = True
            intent = max(0.55, out.intent_score)
        else:
            llm_wants_order = (
                out.is_commercial_request
                and out.intent_score >= 0.45
                and out.lead_type in {LeadType.ORDER, LeadType.UNKNOWN}
            )
            if llm_wants_order:
                lead_type = LeadType.ORDER
                commercial = True
                intent = out.intent_score
            else:
                commercial = False
                if out.lead_type not in {LeadType.ORDER, LeadType.UNKNOWN}:
                    lead_type = out.lead_type
                elif heuristic.lead_type != LeadType.ORDER:
                    lead_type = heuristic.lead_type
                else:
                    lead_type = LeadType.DISCUSSION
                intent = min(out.intent_score, 0.38)
        if not commercial:
            budget = BudgetInfo()
            paid_signal = False
        else:
            budget = heuristic.budget
            paid_signal = heuristic.paid_signal

        category = out.service_category
        if category in {ServiceCategory.NONE, ServiceCategory.OTHER} and heuristic.service_category not in {
            ServiceCategory.NONE,
            ServiceCategory.OTHER,
        }:
            category = heuristic.service_category

        urgency = out.urgency
        urgency_score = _URGENCY_SCORES.get(urgency, 0.25)
        if urgency == Urgency.UNKNOWN and heuristic.urgency != Urgency.UNKNOWN:
            urgency, urgency_score = heuristic.urgency, heuristic.urgency_score

        fit = float(out.feasibility_score)
        # Preserve conservative heuristic caps for low-fit / out-of-scope tasks.
        if heuristic.feasibility_score <= 0.3:
            fit = min(fit, heuristic.feasibility_score + 0.05)
        fit = max(0.03, min(0.97, fit))
        if safety_veto:
            fit = min(fit, 0.2)

        # Language is strictly content-based and limited to ru/en (other -> excluded).
        language = heuristic.language

        summary = truncate(out.task_summary.strip(), 300) if out.task_summary.strip() else heuristic.task_summary
        if not summary:
            summary = heuristic.task_summary
        recommended = heuristic.recommended_service
        if category != heuristic.service_category:
            from .heuristics import RECOMMENDED_SERVICES

            recommended = RECOMMENDED_SERVICES.get(category, SERVICE_LABELS[ServiceCategory.OTHER.value])
        if category in {ServiceCategory.NONE, ServiceCategory.OTHER} and fit >= 0.35:
            recommended = "Разработка под задачу"

        revenue = estimate_revenue(category, out.complexity, language, budget, is_commercial=commercial)

        # Facts stay deterministic. We drop the old revenue assumption and add a new one.
        facts = list(heuristic.facts)
        if category != heuristic.service_category:
            facts = [f for f in facts if "относится к категории" not in f]
            if category not in {ServiceCategory.NONE, ServiceCategory.OTHER}:
                facts.append(f"Задача относится к категории «{SERVICE_LABELS[category.value]}» (уточнено Qwen).")
        if lead_type != heuristic.lead_type:
            facts = [f for f in facts if not f.startswith("Тип публикации:")]
            if lead_type != LeadType.ORDER:
                facts.append(f"Тип публикации: {LEAD_TYPE_LABELS.get(lead_type.value, lead_type.value)} (уточнено Qwen).")
            elif listing:
                facts.append("Публикация размещена в публичной ленте заказов фриланс-площадки: это предложение заказа, а не обычное обсуждение.")
        assumptions = [a for a in heuristic.assumptions if not a.startswith("Потенциальный доход ")]
        out_assumptions = [a for a in out.assumptions if a.strip()][:4]
        assumptions.extend(out_assumptions)
        if revenue.min is not None and revenue.max is not None:
            from ..utils import format_budget

            amount = format_budget(revenue.min, revenue.max, revenue.currency)
            assumptions.append(f"Потенциальный доход {amount} — {revenue.rationale}")
        if paid_signal is False and commercial:
            assumptions.append("Оплата прямо не подтверждена — уточните бюджет и условия до старта.")

        red_flags = list(heuristic.red_flags)
        if safety_veto:
            red_flags.append("Сработала защита: LLM-оценка не может отменить признаки продажи услуг, неоплаты или недопустимой задачи.")
        red_flags.extend(out.red_flags[:4])

        reasoning = f"Qwen: {truncate(out.reasoning.strip(), 460)}" if out.reasoning.strip() else heuristic.reasoning
        if safety_veto:
            reasoning = "Сработала защита правил: " + heuristic.reasoning

        return LeadAnalysis(
            is_commercial_request=commercial,
            lead_type=lead_type,
            direct_contact=heuristic.direct_contact,
            country=heuristic.country,
            intent_score=round(max(0.0, min(1.0, intent)), 3),
            specificity_score=round(out.specificity_score, 3),
            service_category=category,
            service_label=SERVICE_LABELS[category.value],
            task_summary=summary,
            specialist=heuristic.specialist,
            deadline=heuristic.deadline,
            requirements=heuristic.requirements,
            budget=budget,
            paid_signal=paid_signal,
            urgency=urgency,
            urgency_score=round(urgency_score, 3),
            complexity=out.complexity,
            feasibility_score=round(fit, 3),
            estimated_revenue=revenue,
            recommended_service=recommended,
            language=language,
            facts=_dedupe(facts, 8),
            assumptions=_dedupe(assumptions, 8),
            red_flags=_dedupe(red_flags, 7),
            reasoning=reasoning,
            analyzer=f"qwen:{self.client.model}",
            confidence=round(out.confidence, 3),
            llm_candidate=heuristic.llm_candidate,
        )


def language_for_reply(language: str | None) -> Literal["ru", "en"]:
    return "ru" if (language or "").lower().startswith("ru") else "en"
