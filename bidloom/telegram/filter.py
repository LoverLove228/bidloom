"""Cheap relevance pre-filter for Telegram messages.

A message is kept when it matches the editable keyword dictionary OR looks like
a buyer request / budgeted task according to the deterministic heuristics.
Everything else is recorded in the ledger as processed and never shown as a lead.
"""

from __future__ import annotations

from ..ai.heuristics import analyze_heuristics
from ..models import ContactInfo, LeadType, RawPost, ServiceCategory
from ..utils import detect_language
from .keywords import match_keywords

MIN_MESSAGE_LENGTH = 12


def evaluate_telegram_message(text: str, keywords: list[dict]) -> tuple[bool, list[str], str]:
    """Return (relevant, keyword_hits, reason). Only Russian and English messages pass."""
    if not (text or "").strip():
        return False, [], ""
    if detect_language(text) not in {"ru", "en"}:
        return False, [], "other_language"
    hits = match_keywords(text or "", keywords)
    if hits:
        return True, hits, "keywords"
    probe = RawPost(
        source="telegram",
        source_label="Telegram",
        external_id="probe",
        url="https://t.me/probe",
        title=text[:110],
        body=text,
    )
    analysis = analyze_heuristics(probe, ContactInfo())
    if analysis.lead_type == LeadType.ORDER or analysis.is_commercial_request:
        return True, [], "heuristics"
    if (
        analysis.budget.stated
        and analysis.service_category not in {ServiceCategory.NONE, ServiceCategory.OTHER}
        and analysis.intent_score >= 0.2
    ):
        return True, [], "budget+service"
    return False, [], ""
