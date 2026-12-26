"""Hard v5 filtering tests: no UAH/exchanges/other languages/vacancies in main surfaces."""

from __future__ import annotations

import json
import sqlite3
from datetime import timedelta
from pathlib import Path

from bidloom.ai.contacts import extract_contacts
from bidloom.ai.heuristics import analyze_heuristics
from bidloom.analytics import Analytics
from bidloom.config import Settings
from bidloom.db import Database
from bidloom.models import LeadFilters, LeadStatus
from bidloom.ai.scorer import score_lead
from bidloom.source_policy import excluded_source_keys
from bidloom.sources.registry import ADAPTER_ORDER, build_all_adapters
from bidloom.utils import utcnow

TG = dict(source="telegram", source_label="Telegram", raw={"chat_kind": "group"})

VALID_RUB = "Ищу исполнителя для разработки Telegram-бота. Бюджет: 60 000 ₽. Срочно! Пишите @buyer_ok"
VALID_USD = "Looking for a Python developer to build a scraper. Budget $300. Contact me at buyer@stroyka-msk.ru"
FL_RUB = "Нужен парсер товаров на Python. Бюджет 25 000 ₽. Кто может сделать? Пишите @buyer_fl"
FH_UAH = "Семантическое ядро для расширения сайта - 900UAH. Нужно собрать и кластеризовать семантическое ядро для сайта."
TG_EUR = "Ищу разработчика для сайта на WordPress. Бюджет 500 €. Пишите @buyer_eur"
HN_OTHER = "Потрібен розробник для створення сайту. Бюджет 1000 грн. Пишіть @buyer_ua"
NO_CONTACT = "Ищу исполнителя для разработки Telegram-бота с оплатой. Бюджет: 60 000 ₽. Срочно! Пишите в личку."


def _add(repo: Database, make_post, text: str, **kwargs) -> tuple[int, int]:
    kwargs.setdefault("published_at", utcnow() - timedelta(hours=2))
    post = make_post(text, **kwargs)
    post_id, _ = repo.insert_post(post)
    contact = extract_contacts(post)
    analysis = analyze_heuristics(post, contact)
    breakdown = score_lead(post, analysis, contact)
    lead_id = repo.save_lead(post_id, analysis, breakdown, contact)
    repo.mark_post_processed(post_id)
    return lead_id, post_id


def _seed(repo: Database, make_post) -> dict[str, int]:
    ids = {}
    ids["rub"], _ = _add(repo, make_post, VALID_RUB, author_username="buyer_ok", **TG)
    ids["usd"], _ = _add(repo, make_post, VALID_USD, author_username="buyer_us", **TG)
    ids["fl"], _ = _add(repo, make_post, FL_RUB, source="fl_ru", source_label="FL.ru", is_order_listing=True)
    ids["fh"], _ = _add(
        repo, make_post, FH_UAH, source="freelancehunt", source_label="Freelancehunt", is_order_listing=True
    )
    ids["eur"], _ = _add(repo, make_post, TG_EUR, author_username="buyer_eur", **TG)
    ids["other"], _ = _add(
        repo, make_post, HN_OTHER, source="hackernews", source_label="Hacker News", author_username="buyer_ua"
    )
    ids["vacancy"], _ = _add(repo, make_post, VALID_RUB.replace("@buyer_ok", "@buyer_vac"), author_username="buyer_vac", **TG)
    with repo.connect() as conn:
        conn.execute("UPDATE leads SET lead_type = 'vacancy' WHERE id = ?", (ids["vacancy"],))
    ids["nocontact"], _ = _add(
        repo, make_post, NO_CONTACT, source="telegram", source_label="Telegram", raw={"chat_kind": "channel"}
    )
    with repo.connect() as conn:
        for lid, reason in (
            (ids["fl"], "source_not_main"),
            (ids["fh"], "source_not_main"),
            (ids["eur"], "currency_not_supported"),
            (ids["other"], "language_not_ru_en"),
        ):
            row = conn.execute("SELECT status, excluded_reason FROM leads WHERE id = ?", (lid,)).fetchone()
            assert row["status"] == LeadStatus.EXCLUDED.value and row["excluded_reason"] == reason, (lid, reason)
    return ids


def test_hard_filtering_everywhere(repo, settings, make_post):
    ids = _seed(repo, make_post)
    excluded_ids = {ids[k] for k in ("fl", "fh", "eur", "other", "vacancy", "nocontact")}
    allowed_ids = {ids["rub"], ids["usd"]}

    # 1. Main views never contain excluded leads.
    for view in ("all", "best_direct", "today", "budget", "telegram", "ru", "en", "budget_rub", "budget_usd", "no_budget"):
        found = {c.id for c in repo.query_view(view, min_show=0, best_min=0, sort="budget")}
        assert found <= allowed_ids, view
        assert not (found & excluded_ids), view

    # 2. Search ignores every legacy bypass flag.
    for flt in (
        LeadFilters(fresh_days=None),
        LeadFilters(
            only_ru_en=False, include_unsupported_currency=True, include_limited_sources=True,
            contact_group="all", include_noncommercial=True, fresh_days=None,
        ),
        LeadFilters(languages=["other", "uk"], fresh_days=None),
        LeadFilters(lead_types=["vacancy"], fresh_days=None),
        LeadFilters(contact_group="none", fresh_days=None),
    ):
        found = {c.id for c in repo.search_leads(flt)}
        assert found <= allowed_ids and not (found & excluded_ids), flt
    assert {c.id for c in repo.search_leads(LeadFilters(fresh_days=None))} == allowed_ids

    # 3. Filter dropdowns only expose main sources/valid values.
    options = repo.filter_options()
    assert {row["value"] for row in options["sources"]} == {"telegram"}
    assert not ({"fl_ru", "freelancehunt", "freelancer"} & {row["value"] for row in options["sources"]})
    assert "UA" not in {row["value"] for row in options["countries"]}
    assert "vacancy" not in {row["value"] for row in options["lead_types"]}
    options_dump = json.dumps(options, ensure_ascii=False)
    for forbidden in ("fl_ru", "freelancehunt", "freelancer", "UAH"):
        assert forbidden not in options_dump

    # 4. Statistics exclude marketplaces, UAH/EUR/other languages/vacancies/no-contact.
    stats = Analytics(repo, settings).stats()
    assert {row["source"] for row in stats["by_source"]} <= {"telegram", "hackernews"}
    for row in stats["by_source"]:
        if row["source"] != "telegram":
            assert row["commercial"] == 0  # HN post here has an excluded (non-RU/EN) lead
    assert stats["commercial_leads"] == 2
    assert stats["relevant_leads"] == 2
    assert sum(stats["score_histogram"].values()) == 2
    assert stats["by_contact_status"]
    assert {row["status"] for row in stats["by_contact_status"]} <= {"direct", "email"}
    dump = json.dumps(stats, ensure_ascii=False, default=str)
    for forbidden in ("fl_ru", "freelancehunt", "freelancer", "UAH", "грн", "EUR", "€"):
        assert forbidden not in dump, forbidden

    # 5. Diagnostics per-source stats only for main sources and valid leads.
    src_stats = repo.source_stats()
    assert set(src_stats) <= {"telegram", "hackernews"}
    assert not ({"fl_ru", "freelancehunt", "freelancer"} & set(src_stats))
    assert src_stats["telegram"]["suitable"] == 2
    assert src_stats["telegram"]["orders_direct"] == 2
    assert src_stats["telegram"]["orders"] == 3  # + the no-contact section lead (valid order, not direct)
    assert src_stats.get("hackernews", {}).get("orders", 0) == 0

    # 6. Notifications only for valid fresh direct RU/EN RUB/USD orders.
    notified = {c.id for c in repo.leads_for_notification(0.0, limit=50)}
    assert notified == allowed_ids

    # 7. View counts reflect only valid leads; no-contact stays in its separate section.
    counts = repo.view_counts(min_show=0, best_min=0)
    assert counts["all"] == 2
    assert counts["no_contact"] == 1
    no_contact = {c.id for c in repo.query_view("no_contact", min_show=0, best_min=0)}
    assert no_contact == {ids["nocontact"]}

    # 8. Runtime registry and config contain no exchanges/marketplaces.
    all_adapters = build_all_adapters(settings)
    assert not ({"fl_ru", "freelancehunt", "freelancer", "web_search"} & set(ADAPTER_ORDER))
    assert not ({"fl_ru", "freelancehunt", "freelancer", "web_search"} & set(all_adapters))
    project_cfg = json.loads(
        (Path(__file__).resolve().parents[1] / "config" / "sources.json").read_text(encoding="utf-8")
    )
    assert not ({"fl_ru", "freelancehunt", "freelancer", "web_search"} & set(project_cfg))


def test_migration_v5_moves_old_unsuitable_leads_to_excluded_without_deletion(tmp_path, make_post):
    db_path = tmp_path / "legacy_v4.db"
    repo = Database(db_path)
    ids = _seed(repo, make_post)
    total_leads = len(ids)
    with repo.connect() as conn:
        total_posts = conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0]
    # Simulate a v4 database: no excluded_reason column, all leads are 'new'.
    legacy = sqlite3.connect(db_path)
    legacy.execute("ALTER TABLE leads DROP COLUMN excluded_reason")
    legacy.execute("UPDATE leads SET status = 'new'")
    legacy.execute("PRAGMA user_version = 4")
    legacy.commit()
    legacy.close()

    upgraded = Database(db_path)
    with upgraded.connect() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 5
        assert conn.execute("SELECT COUNT(*) FROM leads").fetchone()[0] == total_leads
        assert conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0] == total_posts
        rows = {
            r["id"]: (r["status"], r["excluded_reason"])
            for r in conn.execute("SELECT id, status, excluded_reason FROM leads").fetchall()
        }
    assert rows[ids["rub"]] == ("new", None)
    assert rows[ids["usd"]] == ("new", None)
    assert rows[ids["fl"]] == ("excluded", "source_not_main")
    assert rows[ids["fh"]] == ("excluded", "source_not_main")
    assert rows[ids["eur"]] == ("excluded", "currency_not_supported")
    assert rows[ids["other"]] == ("excluded", "language_not_ru_en")
    assert rows[ids["vacancy"]] == ("excluded", "vacancy")

    # Useful data is preserved (lead, post, contact, scores are not deleted).
    card = upgraded.get_lead(ids["fl"])
    assert card is not None and card.source == "fl_ru" and card.title and card.body
    assert upgraded.get_lead(ids["rub"]).status == LeadStatus.NEW.value

    # Re-opening is idempotent.
    again = Database(db_path)
    with again.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM leads").fetchone()[0] == total_leads
        assert conn.execute("SELECT status FROM leads WHERE id = ?", (ids["fl"],)).fetchone()[0] == "excluded"
