"""Local, interpretable feedback learning.

No data leaves the machine. Each feedback event updates smoothed statistics
for interpretable features (source, service, budget, urgency, language, terms).
The adjustment is a sum of per-feature contributions, clipped to a safe range.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..db import Database
from ..models import (
    FEEDBACK_LABELS,
    FEEDBACK_WEIGHTS,
    FeedbackKind,
    FeedbackRecord,
    LeadAnalysis,
    LeadCard,
    RawPost,
)
from ..utils import top_terms

FEATURE_WEIGHTS: dict[str, float] = {
    "source": 5.0,
    "service": 4.0,
    "budget": 3.0,
    "urgency": 2.0,
    "marketplace": 2.0,
    "lang": 1.0,
    "term": 1.25,
}

FEATURE_LABELS: dict[str, str] = {
    "source": "Источник",
    "service": "Категория услуги",
    "budget": "Бюджет",
    "urgency": "Срочность",
    "marketplace": "Лента заказов",
    "lang": "Язык",
    "term": "Ключевое слово",
}

VALUE_LABELS: dict[str, str] = {
    "source:fl_ru": "FL.ru",
    "source:freelancehunt": "Freelancehunt",
    "source:telegram": "Telegram",
    "source:github": "GitHub",
    "source:hackernews": "Hacker News",
    "source:reddit": "Reddit",
    "source:rss": "RSS",
    "source:web_search": "Веб-поиск",
    "budget:stated": "бюджет указан",
    "budget:none": "бюджет не указан",
    "urgency:high": "срочно",
    "urgency:medium": "средняя срочность",
    "urgency:low": "не срочно",
    "urgency:unknown": "срочность не указана",
    "marketplace:yes": "заказ на площадке",
    "marketplace:no": "обычная публикация",
    "lang:ru": "русский язык",
    "lang:en": "английский язык",
    "lang:other": "другой язык",
}

MAX_TERM_FEATURES = 12


def _term_features(text: str) -> list[str]:
    return [f"term:{word}" for word in top_terms(text, limit=MAX_TERM_FEATURES)]


def features_for_card(card: LeadCard) -> list[str]:
    features = [
        f"source:{card.source}",
        f"service:{card.service_category}",
        f"budget:{'stated' if card.budget_stated else 'none'}",
        f"urgency:{card.urgency}",
        f"marketplace:{'yes' if card.is_order_listing else 'no'}",
        f"lang:{card.language or 'other'}",
    ]
    features.extend(_term_features(card.full_text))
    return features


def features_for_post(post: RawPost, analysis: LeadAnalysis) -> list[str]:
    features = [
        f"source:{post.source}",
        f"service:{analysis.service_category.value}",
        f"budget:{'stated' if analysis.budget.stated else 'none'}",
        f"urgency:{analysis.urgency.value}",
        f"marketplace:{'yes' if post.is_order_listing else 'no'}",
        f"lang:{analysis.language or 'other'}",
    ]
    features.extend(_term_features(post.full_text))
    return features


def feature_weight(feature: str) -> float:
    prefix = feature.split(":", 1)[0]
    return FEATURE_WEIGHTS.get(prefix, 1.0)


def feature_label(feature: str) -> str:
    prefix, _, value = feature.partition(":")
    if feature in VALUE_LABELS:
        return VALUE_LABELS[feature]
    return f"{FEATURE_LABELS.get(prefix, prefix)}: {value}"


@dataclass
class FeedbackApplyResult:
    feedback: FeedbackRecord
    adjustment_now: float
    previous_score: float
    new_score: float
    rescored: list[tuple[int, float, float]]
    learned_features: int
    note: str = ""


class FeedbackLearner:
    def __init__(
        self,
        repo: Database,
        *,
        min_samples: int = 2,
        max_adjustment: float = 12.0,
        enabled: bool = True,
    ):
        self.repo = repo
        self.min_samples = max(1, int(min_samples))
        self.max_adjustment = float(max_adjustment)
        self.enabled = bool(enabled)

    # ---------------------------------------------------------- statistics
    def _stats(self) -> dict[str, tuple[float, float]]:
        return {
            row["feature"]: (float(row["good"]), float(row["bad"]))
            for row in self.repo.list_feature_stats()
        }

    def _contribution(self, feature: str, good: float, bad: float) -> float:
        total = good + bad
        if total < self.min_samples:
            return 0.0
        # Laplace-smoothed share centered at 0.5 -> contribution in [-w, +w].
        good_share = (good + 1.0) / (total + 2.0)
        return (good_share - 0.5) * 2.0 * feature_weight(feature)

    def adjustment_from_features(self, features: list[str], stats: dict[str, tuple[float, float]] | None = None) -> float:
        if not self.enabled:
            return 0.0
        stats = self._stats() if stats is None else stats
        total = 0.0
        for feature in set(features):
            good, bad = stats.get(feature, (0.0, 0.0))
            total += self._contribution(feature, good, bad)
        return round(max(-self.max_adjustment, min(self.max_adjustment, total)), 2)

    def adjustment_for(self, card: LeadCard, stats: dict[str, tuple[float, float]] | None = None) -> float:
        return self.adjustment_from_features(features_for_card(card), stats=stats)

    def adjustment_for_post(self, post: RawPost, analysis: LeadAnalysis) -> float:
        return self.adjustment_from_features(features_for_post(post, analysis))

    def updates_for_feedback(self, features: list[str], kind: str | FeedbackKind) -> dict[str, float]:
        kind_value = kind.value if isinstance(kind, FeedbackKind) else FeedbackKind(str(kind)).value
        weight = FEEDBACK_WEIGHTS[kind_value]
        return {feature: weight for feature in features}

    # ------------------------------------------------------------- actions
    def apply_feedback(self, card: LeadCard, kind: str | FeedbackKind, note: str = "") -> FeedbackApplyResult:
        kind_value = kind.value if isinstance(kind, FeedbackKind) else FeedbackKind(str(kind)).value
        features = features_for_card(card)
        feedback = self.repo.add_feedback(card.id, kind_value, note)
        if self.enabled:
            self.repo.apply_feature_updates(self.updates_for_feedback(features, kind_value))
        stats = self._stats()
        adjustment_now = self.adjustment_from_features(features, stats=stats)
        rescored = self.repo.rescore_leads(lambda c: self.adjustment_from_features(features_for_card(c), stats=stats))
        new_card = self.repo.get_lead(card.id)
        new_score = new_card.score if new_card else card.score
        label = FEEDBACK_LABELS.get(kind_value, kind_value)
        note_text = (
            f"Отзыв «{label}» сохранён. Локальные правила обновлены; "
            f"пересчитано заказов: {len(rescored)}."
            if self.enabled
            else f"Отзыв «{label}» сохранён (обучение отключено в настройках)."
        )
        return FeedbackApplyResult(
            feedback=feedback,
            adjustment_now=adjustment_now,
            previous_score=card.score,
            new_score=new_score,
            rescored=rescored,
            learned_features=len(features),
            note=note_text,
        )

    def clear(self) -> int:
        self.repo.clear_feature_stats()
        rescored = self.repo.rescore_leads(lambda c: 0.0)
        return len(rescored)

    def describe(self) -> list[dict[str, Any]]:
        """Human-readable learned contributions for the UI / CLI."""
        rows: list[dict[str, Any]] = []
        for row in self.repo.list_feature_stats():
            feature = row["feature"]
            contribution = self._contribution(feature, row["good"], row["bad"])
            rows.append(
                {
                    **row,
                    "label": feature_label(feature),
                    "weight": feature_weight(feature),
                    "contribution": round(contribution, 2),
                    "active": row["samples"] >= self.min_samples,
                    "direction": "up" if contribution > 0.01 else ("down" if contribution < -0.01 else "neutral"),
                }
            )
        rows.sort(key=lambda r: (-abs(r["contribution"]), -r["samples"], r["feature"]))
        return rows

    def summary(self) -> dict[str, Any]:
        rows = self.describe()
        return {
            "learned_features": sum(1 for r in rows if r["active"]),
            "total_features": len(rows),
            "positive": [r["label"] for r in rows if r["active"] and r["contribution"] > 0.01][:8],
            "negative": [r["label"] for r in rows if r["active"] and r["contribution"] < -0.01][:8],
            "enabled": self.enabled,
            "min_samples": self.min_samples,
            "max_adjustment": self.max_adjustment,
        }
