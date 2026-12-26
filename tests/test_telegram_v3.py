# -*- coding: utf-8 -*-
"""Tests for v3: Telegram-first features, source ledger, keywords, and EXE data paths."""

from __future__ import annotations

import json
import sys
import time
from datetime import timedelta
from pathlib import Path

import pytest

from bidloom.ai.contacts import extract_contacts
from bidloom.ai.heuristics import analyze_heuristics
from bidloom.config import Settings, app_data_root, resolve_env_path
from bidloom.db import Database
from bidloom.models import (
    ContactInfo,
    LeadFilters,
    LeadStatus,
    LeadType,
    RawPost,
    ServiceCategory,
)
from bidloom.pipeline import CollectionPipeline, RunReport
from bidloom.telegram.collector import TelegramCollector
from bidloom.telegram.discovery import (
    Candidate,
    candidates_from_saved_messages,
    candidates_from_text,
    extract_usernames_from_text,
    merge_candidates,
)
from bidloom.telegram.filter import evaluate_telegram_message
from bidloom.telegram.gateway import (
    NO_ACCESS_MESSAGE,
    ResolvedChat,
    TelegramAccessError,
    TelegramFloodWait,
    TelegramMessageData,
)
from bidloom.telegram.keywords import (
    DEFAULT_HASHTAGS,
    DEFAULT_PHRASES,
    KeywordError,
    keyword_matches,
    match_keywords,
    normalize_hashtag,
    normalize_phrase,
)
from bidloom.telegram.links import parse_telegram_link
from bidloom.telegram.monitor import TelegramMonitorJob
from bidloom.telegram.service import TelegramService
from bidloom.telegram.store import (
    TelegramSourceError,
    TelegramSourceStore,
    add_keyword,
    ensure_default_keywords,
    list_keywords,
    remove_keyword,
    restore_default_keywords,
    set_keyword_enabled,
)
from bidloom.utils import utcnow

EXAMPLE = (
    "#ищу\nПривет! Ищу разработчика для создания сайта. Нужно сделать сайт с нуля. "
    "Бюджет 145000 рублей. Если есть опыт и интерес, пишите!"
)


# ---------------------------------------------------------------------------
# Links
# ---------------------------------------------------------------------------

def test_parse_telegram_links_all_formats():
    pub = parse_telegram_link("https://t.me/channel_name/123")
    assert pub.kind == "public" and pub.username == "channel_name" and pub.message_id == 123
    assert pub.canonical_link == "https://t.me/channel_name/123"

    private = parse_telegram_link("https://t.me/c/3134541288/15925")
    assert private.kind == "private" and private.internal_chat_id == 3134541288 and private.message_id == 15925
    assert private.canonical_link == "https://t.me/c/3134541288/15925"

    invite = parse_telegram_link("https://t.me/+AbCdEfGhIjKlMnOpQrSt")
    assert invite.kind == "invite" and invite.invite_hash == "AbCdEfGhIjKlMnOpQrSt"
    legacy = parse_telegram_link("t.me/joinchat/AbCdEfGhIjKlMnOpQrSt")
    assert legacy.kind == "invite" and legacy.invite_hash == "AbCdEfGhIjKlMnOpQrSt"

    assert parse_telegram_link("@my_channel").username == "my_channel"
    assert parse_telegram_link("my_channel").username == "my_channel"
    preview = parse_telegram_link("https://t.me/s/my_channel/77")
    assert preview.kind == "public" and preview.username == "my_channel" and preview.message_id == 77

    for bad in ("https://example.com/channel", "https://t.me/c/notanumber/1", "https://t.me/+x", "ab", "https://t.me/joinchat/", ""):
        link = parse_telegram_link(bad)
        assert not link.is_valid, bad
        assert link.error


# ---------------------------------------------------------------------------
# Keyword dictionary
# ---------------------------------------------------------------------------

def test_keyword_normalization_and_matching():
    assert normalize_hashtag("ищу") == "#ищу"
    assert normalize_hashtag("#Ищу") == "#ищу"
    with pytest.raises(KeywordError):
        normalize_hashtag("#bad tag")
    assert normalize_phrase("  Нужен   Telegram-бот! ") == "нужен telegram-бот"
    with pytest.raises(KeywordError):
        normalize_phrase("a")

    text = "#ищу\nНУЖЕН Telegram бот для магазина. Готов заплатить. #ищуисполнителя"
    assert keyword_matches(text, "#ищу") is True
    assert keyword_matches(text, "#ищуисполнителя") is True
    assert keyword_matches(text, "#ищуразработчика") is False
    assert keyword_matches(text, "нужен telegram-бот") is True  # hyphen/space interchangeable
    assert keyword_matches(text, "готов заплатить") is True
    assert keyword_matches("Ищу разработчика для сайта", "ищу разработчика") is True
    assert keyword_matches("Передышка нужна", "нужен") is False

    keywords = [
        {"value": "#ищу", "enabled": True}, {"value": "#бот", "enabled": True},
        {"value": "готов заплатить", "enabled": False},
    ]
    hits = match_keywords("Ищу разработчика. #ищу #бот", keywords)
    assert hits == ["#ищу", "#бот"]  # disabled keyword is ignored
    assert len(DEFAULT_HASHTAGS) >= 20 and len(DEFAULT_PHRASES) >= 50


def test_keyword_dictionary_crud_and_defaults(repo):
    inserted = ensure_default_keywords(repo)
    assert inserted == len(DEFAULT_HASHTAGS) + len(DEFAULT_PHRASES)
    assert ensure_default_keywords(repo) == 0  # seeded once
    all_kw = list_keywords(repo)
    assert sum(1 for k in all_kw if k["kind"] == "hashtag") == len(DEFAULT_HASHTAGS)
    assert sum(1 for k in all_kw if k["kind"] == "phrase") == len(DEFAULT_PHRASES)

    added = add_keyword(repo, "#мойзаказ")
    assert added["kind"] == "hashtag" and added["language"] == "ru"
    phrase = add_keyword(repo, "Нужен срочно верстальщик")
    assert phrase["kind"] == "phrase"
    with pytest.raises(KeywordError):
        add_keyword(repo, "#мойзаказ")
    assert set_keyword_enabled(repo, added["id"], False) is True
    enabled_values = {k["value"] for k in list_keywords(repo, enabled_only=True)}
    assert "#мойзаказ" not in enabled_values
    assert remove_keyword(repo, added["id"]) is True
    assert remove_keyword(repo, added["id"]) is False

    # User deletes everything: defaults are not silently re-seeded.
    for k in list_keywords(repo):
        remove_keyword(repo, k["id"])
    assert list_keywords(repo) == []
    assert ensure_default_keywords(repo) == 0
    assert restore_default_keywords(repo) == len(DEFAULT_HASHTAGS) + len(DEFAULT_PHRASES)


# ---------------------------------------------------------------------------
# Smart recognition (Telegram target example + new categories/extractions)
# ---------------------------------------------------------------------------

def _analyze(text: str, **kw):
    post = RawPost(source="telegram", source_label="Telegram", external_id="x", url="https://t.me/test/1", title=text[:90], body=text, **kw)
    return analyze_heuristics(post, extract_contacts(post))


def test_target_example_is_priority_lead_with_budget_extraction():
    a = _analyze(EXAMPLE)
    assert a.lead_type == LeadType.ORDER and a.is_commercial_request is True
    assert a.service_category == ServiceCategory.WEB
    assert a.budget.stated is True and (a.budget.min, a.budget.max, a.budget.currency) == (145000.0, 145000.0, "RUB")
    assert a.specialist == "Разработчик"
    assert a.requirements == ["Нужно сделать сайт с нуля."]
    assert a.intent_score >= 0.9 and a.feasibility_score >= 0.7


def test_telegram_dictionary_phrases_are_recognized():
    orders = [
        "Ищу разработчика.", "Нужен программист.", "Нужно сделать сайт.", "Кто возьмётся за проект?",
        "Ищу исполнителя.", "Есть оплачиваемая задача.", "Готов заплатить.", "Нужен Telegram-бот.",
        "Нужна автоматизация.", "Требуется создать интернет-магазин.", "Ищу человека для разработки.",
        "Есть бюджет на разработку.", "Нужен фрилансер.", "Требуется разработка сайта.",
        "Looking for a developer.", "Need a programmer.", "Need a website.", "Looking for a freelancer.",
        "Willing to pay.", "Need a Telegram bot.", "Need automation.", "I have a budget for a website.",
        "Hiring a developer.", "Can someone build a Telegram bot?",
    ]
    for text in orders:
        a = _analyze(text)
        assert a.lead_type == LeadType.ORDER and a.is_commercial_request is True, (text, a.lead_type, a.intent_score, a.reasoning)


def test_new_service_categories_and_deadline_requirements():
    store_task = _analyze("Нужен интернет-магазин на WordPress. Бюджет 80000 руб. Срок: 3 недели. Требования: опыт от 2 лет, знание WooCommerce.")
    assert store_task.service_category == ServiceCategory.ECOMMERCE and store_task.budget.stated
    assert store_task.deadline and "3 недели" in store_task.deadline
    assert any("WooCommerce" in r for r in store_task.requirements)

    parser_task = _analyze("Нужен парсер товаров с сайта на Python. Бюджет 20000 руб")
    assert parser_task.service_category == ServiceCategory.PARSER and parser_task.is_commercial_request

    fix_task = _analyze("Нужно исправить ошибку в скрипте Python. Бюджет 5000 руб")
    assert fix_task.service_category == ServiceCategory.BUGFIX and fix_task.is_commercial_request

    # No explicit deadline/budget: nothing is invented.
    vague = _analyze("Ищу разработчика для создания сайта. Нужно сделать сайт с нуля.")
    assert vague.deadline is None and vague.budget.stated is False and vague.budget.min is None
    # A price like "до 50000 руб" is not a deadline.
    priced = _analyze("Нужен сайт. Бюджет до 50000 руб.")
    assert priced.deadline is None and priced.budget.stated is True


# ---------------------------------------------------------------------------
# Source store + ledger
# ---------------------------------------------------------------------------

def test_telegram_source_store_crud_and_stats(repo):
    store = TelegramSourceStore(repo)
    src = store.add_source(username="orders_channel", title="Заказы", kind="channel")
    assert src.enabled and src.handle == "orders_channel" and src.link == "https://t.me/orders_channel"
    with pytest.raises(TelegramSourceError):
        store.add_source(username="orders_channel")
    with pytest.raises(TelegramSourceError):
        store.add_source(username="bad name!")

    priv = store.add_source(internal_id=3134541288, link="https://t.me/c/3134541288", title="Закрытая беседа")
    assert priv.handle == "c3134541288" and priv.internal_id == 3134541288
    inv = store.add_source(invite_hash="AbCdEfGhIjKlMnOp", link="https://t.me/+AbCdEfGhIjKlMnOp")
    assert inv.invite_hash and inv.username is None

    assert store.find_by_username("@ORDERS_CHANNEL").id == src.id
    assert store.find_by_chat_id(3134541288).id == priv.id
    store.set_enabled(src.id, False)
    assert [s.id for s in store.list_sources(enabled_only=True)] == [priv.id, inv.id]

    store.record_check(src.id, status="error", error="нет доступа", success=False)
    s = store.get_source(src.id)
    assert s.source_status == "error" and s.last_error == "нет доступа" and s.last_check_at and s.last_success_at is None
    updated = store.record_scan(src.id, processed_delta=3, matched_delta=1, last_message_id=150, status="ok", error=None, title="Новое имя", kind="group")
    assert updated.source_status == "ok" and updated.processed_messages == 3 and updated.matched_messages == 1
    assert updated.last_message_id == 150 and updated.title == "Новое имя" and updated.kind == "group"
    assert updated.last_success_at is not None and updated.last_error is None

    assert store.mark_message(src.id, 10, matched=False) is True
    assert store.mark_message(src.id, 10, matched=False) is False
    assert store.mark_message(src.id, 11, matched=True, lead_id=None, ) is True
    assert store.is_processed(src.id, 10) and not store.is_processed(src.id, 12)
    assert store.processed_ids(src.id, [9, 10, 11, 12]) == {10, 11}
    store.link_message_to_lead(src.id, 11, 99)
    with repo.connect() as conn:
        row = conn.execute("SELECT lead_id, matched FROM telegram_messages WHERE source_id=? AND message_id=11", (src.id,)).fetchone()
        assert row["lead_id"] == 99 and row["matched"] == 1
    stats = store.stats()
    assert stats["total"] == 3 and stats["enabled"] == 2 and stats["ledger_total"] == 2
    assert store.remove_source(src.id) is True
    assert store.get_source(src.id) is None and store.is_processed(src.id, 10) is False
    assert store.remove_source(99999) is False


# ---------------------------------------------------------------------------
# Fake gateway + collector/adapter/service tests
# ---------------------------------------------------------------------------

class FakeGateway:
    def __init__(self, messages=None, *, configured=True, session_exists=True, resolve_result=None, errors=None, link_result=None):
        self.messages = messages or []
        self.configured = configured
        self.session_exists = session_exists
        self.resolve_result = resolve_result
        self.errors = errors or {}
        self.link_result = link_result
        self.fetch_calls: list[dict] = []
        self.sent_codes: list[str] = []

    def fetch_messages(self, source, *, limit=100, min_id=0, since=None):
        name = source.get("username") if isinstance(source, dict) else getattr(source, "username", None)
        self.fetch_calls.append({"username": name, "limit": limit, "min_id": min_id, "since": since})
        if name in self.errors:
            raise self.errors[name]
        msgs = [m for m in self.messages if (name is None or m.chat_username == name)]
        msgs = [m for m in msgs if (min_id == 0 or m.message_id > min_id)]
        if since is not None:
            msgs = [m for m in msgs if m.date is not None and m.date >= since]
        msgs.sort(key=lambda m: m.message_id, reverse=True)
        return msgs[:limit]

    def resolve(self, target):
        if isinstance(self.resolve_result, Exception):
            raise self.resolve_result
        if self.resolve_result is not None:
            return self.resolve_result
        return ResolvedChat(accessible=True, can_read=True, title="Заказы Telegram", kind="channel", username="demo_channel", chat_id=3134541288, internal_id=3134541288, link="https://t.me/demo_channel")

    def check_link(self, link, *, limit=3):
        if self.link_result is not None:
            return self.link_result
        return {"accessible": False, "readable": False, "error": NO_ACCESS_MESSAGE, "kind": link.kind}

    def status(self):
        return {"configured": self.configured, "session_exists": self.session_exists, "authorized": bool(self.configured and self.session_exists), "user": {"username": "me"} if self.configured and self.session_exists else None, "error": None if self.configured else "Не заданы ключи", "session_path": "x", "network_error": False}

    def send_code(self, phone):
        self.sent_codes.append(phone)
        return {"sent": True, "already_authorized": False}

    def logout(self):
        return {"ok": True, "removed": True, "warning": None}

    def cancel_login(self, phone=None):
        return None


def _msg(mid: int, text: str, *, date=None, username="demo_channel", chat="Заказы Telegram", kind="channel", broadcast=True, sender=None, sender_url=None, internal_id=None):
    return TelegramMessageData(
        message_id=mid, text=text, date=date or utcnow(), chat_title=chat, chat_username=username,
        chat_kind=kind, chat_id=internal_id, internal_id=internal_id, sender_name=sender or chat,
        sender_username=sender, sender_url=sender_url, is_broadcast=broadcast,
        link=f"https://t.me/{username}/{mid}" if username else f"https://t.me/c/{internal_id}/{mid}",
    )


def test_collector_dedupes_filters_and_records_ledger(repo, settings):
    source = TelegramSourceStore(repo).add_source(username="demo_channel", title="Заказы Telegram")
    now = utcnow()
    fake = FakeGateway([
        _msg(101, EXAMPLE, date=now),
        _msg(102, "Просто обсуждаем погоду и выходные, ничего не нужно.", date=now),
        _msg(103, "Ищу заказы на разработку. Делаю сайты и боты. #фриланс", date=now),
        _msg(99, EXAMPLE, date=now - timedelta(days=60)),  # outside the 30-day history window
    ])
    collector = TelegramCollector(repo, settings, gateway=fake)
    res = collector.collect_source(source, limit=100)
    assert res.status == "ok" and res.fetched == 3  # id 99 excluded by the history window
    assert [p.external_id for p in res.posts] == ["demo_channel/101", "demo_channel/103"]
    assert fake.fetch_calls[0]["since"] is not None and fake.fetch_calls[0]["min_id"] == 0

    # Irrelevant message recorded as processed, candidates are NOT marked until pipeline ingests them.
    store = TelegramSourceStore(repo)
    assert store.is_processed(source.id, 102) is True
    assert store.is_processed(source.id, 101) is False
    first = res.posts[0]
    assert first.source == "telegram" and first.community == "Заказы Telegram" and first.url == "https://t.me/demo_channel/101"
    assert first.raw["telegram_source_id"] == source.id and first.raw["message_id"] == 101
    assert "budget+service" in (first.raw["filter_reason"], "keywords", "heuristics") or first.raw["filter_reason"]
    assert {"#ищу", "ищу разработчика", "нужно сделать сайт"} <= set(first.raw["keyword_hits"])
    assert first.raw["via"] == "telethon"

    # Simulate pipeline ingestion (marks candidates in the ledger) and repeat the scan.
    for p in res.posts:
        if store.mark_message(source.id, p.raw["message_id"], matched=True):
            store.record_scan(source.id, processed_delta=1, matched_delta=1)
    res2 = collector.collect_source(source, limit=100)
    assert res2.fetched == 3 and res2.posts == [] and res2.skipped_existing == 3
    refreshed = store.get_source(source.id)
    # All messages are processed now -> last_message_id advanced.
    assert refreshed.last_message_id == 103
    assert refreshed.processed_messages == 3  # 102 skipped + 101/103 matched
    assert refreshed.matched_messages == 2
    assert refreshed.last_success_at is not None and refreshed.source_status == "ok"

    # Next incremental scan asks Telegram only for messages newer than 103.
    res3 = collector.collect_source(refreshed, limit=100)
    assert fake.fetch_calls[-1]["min_id"] == 103 and fake.fetch_calls[-1]["since"] is None
    assert res3.posts == [] and res3.fetched == 0


def test_collector_handles_no_access_and_floodwait(repo, settings):
    store = TelegramSourceStore(repo)
    src = store.add_source(username="demo_channel")
    collector = TelegramCollector(repo, settings, gateway=FakeGateway(errors={"demo_channel": TelegramAccessError(NO_ACCESS_MESSAGE)}))
    res = collector.collect_source(src)
    assert res.status == "no_access" and NO_ACCESS_MESSAGE in (res.error or "")
    assert store.get_source(src.id).source_status == "no_access"
    assert store.get_source(src.id).last_error == NO_ACCESS_MESSAGE

    fake_flood = FakeGateway(errors={"demo_channel": TelegramFloodWait("FloodWait: подождите 120 с", wait_seconds=120)})
    res2 = TelegramCollector(repo, settings, gateway=fake_flood).collect_source(store.get_source(src.id))
    assert res2.status == "flood_wait" and res2.flood_wait_seconds == 120
    assert store.get_source(src.id).source_status == "flood_wait" and "FloodWait" in store.get_source(src.id).last_error

    # Private sources cannot be read without Telethon (public preview requires username).
    priv = store.add_source(internal_id=3134541288)
    res3 = TelegramCollector(repo, settings, gateway=None).collect_source(priv)
    assert res3.status == "no_access" and "Telethon" in (res3.error or "")


def test_pipeline_ingests_telegram_and_marks_ledger(repo, settings, monkeypatch):
    import bidloom.telegram.gateway as gateway_module
    from bidloom.telegram.store import bootstrap_telegram_sources, ensure_default_keywords

    tg_settings = settings.model_copy(update={"telegram_api_id": 12345, "telegram_api_hash": "testhash", "telegram_session": str(Path(settings.resolved_data_dir) / "sess")})
    tg_settings.ensure_dirs()
    Path(str(tg_settings.resolved_telegram_session) + ".session").write_bytes(b"")  # pretend an authorized session exists
    now = utcnow()
    fake = FakeGateway([
        _msg(101, EXAMPLE, date=now),
        _msg(102, "Просто обсуждаем погоду и выходные, ничего не нужно.", date=now),
        _msg(103, "Нужен Telegram-бот для магазина. Бюджет 60 000 ₽.", date=now, username="orders_chat", chat="Чат заказчиков", kind="group", broadcast=False, sender="buyer_person", sender_url="https://t.me/buyer_person"),
    ])
    monkeypatch.setattr(gateway_module, "TelegramGateway", lambda _settings: fake)

    bootstrap_telegram_sources(tg_settings, repo)
    ensure_default_keywords(repo)
    store = TelegramSourceStore(repo)
    src = store.find_by_username("demo_channel")
    assert src is not None  # bootstrapped from config/sources.json public_channels
    store.add_source(username="orders_chat", title="Чат заказчиков", kind="group")

    pipeline = CollectionPipeline(tg_settings, repo)
    report = pipeline.run(source_keys=["telegram"], notify=False)
    assert report.new_posts == 2 and report.commercial_leads == 2 and report.errors == 0
    # v4: only the public group message (103) is a direct contact; the broadcast
    # channel post (101) has no confirmed way to reach the author -> no draft.
    assert report.drafts_created == 1

    telegram_view = repo.query_view("telegram", min_show=0, best_min=0, sort="budget")
    assert len(telegram_view) == 1  # only the direct group lead is in the main Telegram list
    # Hard v5: search never returns the no-contact broadcast channel lead.
    found = repo.search_leads(
        LeadFilters(sources=["telegram"], contact_group="all", fresh_days=None)
    )
    assert {c.id for c in found} == {telegram_view[0].id}
    with repo.connect() as conn:
        site_row = conn.execute(
            "SELECT l.id FROM leads l JOIN posts p ON p.id = l.post_id WHERE p.body LIKE ? LIMIT 1",
            ("%создания сайта%",),
        ).fetchone()
    site_lead = repo.get_lead(int(site_row["id"]))
    assert site_lead.source == "telegram" and site_lead.budget_currency == "RUB" and site_lead.budget_max == 145000
    assert site_lead.community == "Заказы Telegram" and site_lead.url == "https://t.me/demo_channel/101"
    assert site_lead.specialist == "Разработчик" and site_lead.requirements == ["Нужно сделать сайт с нуля."]
    assert site_lead.reply is None and site_lead.variants == []
    assert site_lead.contact_status == "not_found"  # broadcast channel post: no direct contact
    assert site_lead.direct_contact is False
    # It is visible only in the dedicated "Нет прямого контакта" section.
    assert [c.id for c in repo.query_view("no_contact", min_show=0, best_min=0)] == [site_lead.id]
    bot_lead = telegram_view[0]
    assert "Telegram-бот" in bot_lead.body and "60 000" in bot_lead.body
    assert bot_lead.author_username == "buyer_person" and bot_lead.contact.profile_url == "https://t.me/buyer_person"
    assert bot_lead.contact_status == "direct"  # public author profile in a group
    assert bot_lead.reply is not None and len(bot_lead.variants) == 4
    assert bot_lead.community == "Чат заказчиков" and bot_lead.url == "https://t.me/orders_chat/103"

    # Ledger: matched messages linked to leads, irrelevant one recorded as not matched.
    for s in store.list_sources():
        if s.username == "demo_channel":
            assert store.is_processed(s.id, 101) and store.is_processed(s.id, 102) and not store.is_processed(s.id, 103)
            assert store.get_source(s.id).matched_messages == 1 and store.get_source(s.id).processed_messages == 2
        if s.username == "orders_chat":
            assert store.is_processed(s.id, 103) and store.get_source(s.id).matched_messages == 1

    # Second run: ledger prevents re-ingestion; last_message_id advances; nothing duplicated.
    report2 = CollectionPipeline(tg_settings, repo).run(source_keys=["telegram"], notify=False)
    assert report2.new_posts == 0 and report2.duplicates == 0 and len(repo.query_view("all", min_show=0, best_min=0)) == 1
    last_by_name = {s.username: s.last_message_id for s in store.list_sources()}
    assert last_by_name == {"demo_channel": 102, "orders_chat": 103}
    report3 = CollectionPipeline(tg_settings, repo).run(source_keys=["telegram"], notify=False)
    assert report3.new_posts == 0
    assert [c["min_id"] for c in fake.fetch_calls[-2:]] == [102, 103]
    assert all(c["since"] is None for c in fake.fetch_calls[-2:])

    # Budget filter works for Telegram leads: strict main view only has the direct
    # group lead; the no-contact channel post is never returned by search.
    budget_strict = repo.search_leads(LeadFilters(sources=["telegram"], budget="stated", sort="budget"))
    assert [c.budget_max for c in budget_strict] == [60000.0]
    budget_all = repo.search_leads(LeadFilters(sources=["telegram"], budget="stated", sort="budget", contact_group="all", fresh_days=None))
    assert [c.budget_max for c in budget_all] == [60000.0]
    assert len(repo.search_leads(LeadFilters(sources=["telegram"], budget="not_stated", contact_group="all", fresh_days=None))) == 0


def test_service_links_import_check_and_status(repo, settings):
    fake = FakeGateway()
    svc = TelegramService(repo, settings_loader=lambda _r: settings, gateway_factory=lambda _s: fake)

    # Add by username, public link with message, private /c/ link, invite link.
    s1 = svc.add_source_from_input("https://t.me/channel_name/123")
    assert s1.username == "channel_name" and s1.link == "https://t.me/channel_name"
    s2 = svc.add_source_from_input("@my_channel")
    assert s2.username == "my_channel"
    s3 = svc.add_source_from_input("https://t.me/c/3134541288/15925")
    assert s3.internal_id == 3134541288 and s3.link == "https://t.me/c/3134541288"
    s4 = svc.add_source_from_input("https://t.me/+AbCdEfGhIjKlMnOpQrSt")
    assert s4.invite_hash == "AbCdEfGhIjKlMnOpQrSt"
    for bad in ("https://example.com/x", "https://t.me/+x", "bad name!"):
        with pytest.raises(TelegramSourceError):
            svc.add_source_from_input(bad)

    # Import TXT and CSV.
    txt = "# comment\nhttps://t.me/import_one\n@import_two\nimport_two\nbad name!\nhttps://example.com/nope\n"
    imported = svc.import_sources(txt.encode("utf-8"), "list.txt")
    assert len(imported["added"]) == 2 and len(imported["skipped"]) == 1 and len(imported["errors"]) == 2
    csv_data = "link,name\nhttps://t.me/import_three,Канал 3\nhttps://t.me/channel_name,Дубль\n"
    imported_csv = svc.import_sources(csv_data.encode("utf-8"), "list.csv")
    assert len(imported_csv["added"]) == 1 and len(imported_csv["skipped"]) == 1 and imported_csv["errors"] == []
    assert TelegramSourceStore(repo).find_by_username("import_three").title == "Канал 3"

    # check_link: private link without access -> clear reason; accessible public message -> info.
    res = svc.check_link("https://t.me/c/3134541288/15925", limit=3)
    assert res["accessible"] is False and res["can_add"] is False and NO_ACCESS_MESSAGE in (res["error"] or "")
    assert "не состоит" in res["error"] and "доступа" in res["error"]
    fake.link_result = {
        "accessible": True, "readable": True, "error": None, "kind": "channel", "title": "Заказы",
        "username": "found_channel", "chat_id": 555, "internal_id": 555, "link": "https://t.me/found_channel/9",
        "message_id": 9, "message_text": EXAMPLE, "message_date": utcnow(), "sender_username": None, "sender_name": "Заказы",
        "sample_messages": [{"message_id": 9, "text": EXAMPLE, "date": utcnow(), "link": "https://t.me/found_channel/9"}],
    }
    ok = svc.check_link("https://t.me/found_channel/9", limit=3)
    assert ok["accessible"] and ok["readable"] and ok["can_add"] and ok["relevance_score"] == 1.0
    added = svc.add_resolved_source(ok["info"])
    assert added.username == "found_channel" and added.kind == "channel" and added.title == "Заказы"
    again = svc.check_link("https://t.me/found_channel/9")
    assert again["already_added"] is True and again["can_add"] is False

    # check_source with working gateway: reading + relevance + timestamps persisted.
    src = added
    fake.resolve_result = ResolvedChat(accessible=True, can_read=True, title="Заказы", kind="channel", username="found_channel", chat_id=555, internal_id=555, link="https://t.me/found_channel")
    fake.messages = [_msg(201, EXAMPLE, username="found_channel", chat="Заказы"), _msg(202, "Погода сегодня отличная, идём гулять", username="found_channel", chat="Заказы")]
    result = svc.check_source(src.id, limit=3)
    assert result["ok"] and result["status"] == "ok" and result["via"] == "telethon"
    assert result["messages_checked"] == 2 and result["relevant"] == 1 and result["relevance_score"] == 0.5
    saved = TelegramSourceStore(repo).get_source(src.id)
    assert saved.source_status == "ok" and saved.last_check_at is not None and saved.last_success_at is not None
    assert saved.relevance_score == 0.5 and saved.title == "Заказы"

    # No access resolve -> documented status.
    src_priv = TelegramSourceStore(repo).add_source(internal_id=777)
    fake.resolve_result = ResolvedChat(accessible=False, can_read=False, error=NO_ACCESS_MESSAGE)
    no_access = svc.check_source(src_priv.id)
    assert no_access["status"] == "no_access" and NO_ACCESS_MESSAGE in no_access["error"]
    assert TelegramSourceStore(repo).get_source(src_priv.id).source_status == "no_access"

    # Missing API keys -> honest error, nothing hidden (private source cannot use web preview).
    fake_off = FakeGateway(configured=False, session_exists=False)
    svc_off = TelegramService(repo, settings_loader=lambda _r: settings, gateway_factory=lambda _s: fake_off)
    off = svc_off.check_source(src_priv.id)
    assert off["ok"] is False and "Telethon" in off["error"]
    link_off = svc_off.check_link("https://t.me/channel_name/1")
    assert link_off["valid"] and not link_off["accessible"] and "API_ID" in link_off["error"]
    st = svc_off.connection_status()
    assert st["configured"] is False and st["error"]


def test_service_check_source_public_preview_fallback(repo, settings, monkeypatch):
    import bidloom.telegram.service as service_module

    src = TelegramSourceStore(repo).add_source(username="demo_channel", title="Demo")
    fake_off = FakeGateway(configured=False, session_exists=False)

    def fake_preview(username, limit=3, timeout=10.0):
        return [
            _msg(1, EXAMPLE, username="demo_channel", chat="Demo"),
            _msg(2, "Просто болтаем о жизни", username="demo_channel", chat="Demo"),
        ], "Demo"

    monkeypatch.setattr(service_module, "fetch_public_preview_messages", fake_preview)
    svc = TelegramService(repo, settings_loader=lambda _r: settings, gateway_factory=lambda _s: fake_off)
    res = svc.check_source(src.id, limit=3)
    assert res["ok"] and res["via"] == "public_preview" and res["relevance_score"] == 0.5
    saved = TelegramSourceStore(repo).get_source(src.id)
    assert saved.source_status == "ok" and saved.last_success_at is not None and saved.kind == "channel"


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

def test_discovery_mentions_manual_and_merge(repo, settings):
    assert extract_usernames_from_text("Пишите в @orders_hub или смотрите https://t.me/freelance_orders/12 и @BotFather, @some_bot") == ["freelance_orders", "orders_hub"]
    cands = candidates_from_text("https://t.me/chan_alpha/55, Канал Альфа\n@chan_beta\nchan_alpha\n# comment\nbad name!\n", origin="manual")
    assert [(c.value, c.origin) for c in cands] == [("@chan_alpha", "manual"), ("@chan_beta", "manual")]
    merged = merge_candidates(cands, [Candidate("@chan_alpha", "web", "поиск", 2), Candidate("@chan_gamma", "catalog", "каталог", 1)])
    assert merged[0].value == "@chan_alpha" and merged[0].mentions == 3 and "поиск" in merged[0].detail
    assert {c.value for c in merged} == {"@chan_alpha", "@chan_beta", "@chan_gamma"}

    # Mentions inside saved Telegram messages.
    post = RawPost(source="telegram", source_label="Telegram", external_id="demo_channel/1", url="https://t.me/demo_channel/1", title="t", body="Ищу разработчика. Заказы ещё тут: @orders_hub и https://t.me/chan_alpha/9")
    pid, _ = repo.insert_post(post)
    mentions = candidates_from_saved_messages(repo)
    assert {c.value for c in mentions} == {"@orders_hub", "@chan_alpha"}


def test_discovery_web_and_catalogs_with_mocked_http(settings, monkeypatch):
    import bidloom.telegram.discovery as discovery

    rss = """<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel><title>Bing</title>
    <item><title>Telegram: Contact @web_found_chan</title><link>https://t.me/web_found_chan</link><description>Ищу разработчика</description></item>
    <item><title>Обычный сайт</title><link>https://example.org/page</link><description>Нужен разработчик, пишите в @not_tg_result</description></item>
    <item><title>Ещё канал</title><link>https://www.bing.com/ck/a?u=a1aHR0cHM6Ly90Lm1lL2NhdGFsb2dfZm91bmQ&ntb=1</link><description>#ищу</description></item>
    </channel></rss>"""

    class Resp:
        def __init__(self, content: bytes, text: str = ""):
            self.content = content
            self.text = text

    def fake_request(method, url, **kwargs):
        if "bing.com" in url:
            return Resp(rss.encode("utf-8"))
        return Resp(b"", '<html><body><a href="https://t.me/html_found_chan">Канал</a><a href="https://t.me/share/url">share</a> @mention_chan</body></html>')

    monkeypatch.setattr(discovery, "http_request", fake_request)
    web, web_errors = discovery.candidates_from_web(settings, ['site:t.me "ищу разработчика"'])
    assert web_errors == []
    web_values = {c.value for c in web}
    assert "@web_found_chan" in web_values and "@catalog_found" in web_values
    assert "@not_tg_result" not in web_values  # result must point to Telegram / mention t.me
    no_robots = settings.model_copy(update={"respect_robots_txt": False})
    cats, cat_errors = discovery.candidates_from_catalogs(no_robots, ["https://catalog.example/tg"])
    assert cat_errors == []
    assert {c.value for c in cats} == {"@html_found_chan", "@mention_chan"}


# ---------------------------------------------------------------------------
# Monitor job (background polling)
# ---------------------------------------------------------------------------

class _FakeMonitorPipeline:
    def __init__(self, delay: float = 0.0, fail: bool = False):
        self.delay = delay
        self.fail = fail
        self.calls = 0

    def run(self, *, source_keys=None, notify=True, cancel_event=None, cancel_check=None):
        self.calls += 1
        if self.fail:
            raise RuntimeError("fake monitor failure")
        if self.delay:
            deadline = time.time() + self.delay
            while time.time() < deadline:
                if cancel_event is not None and cancel_event.is_set():
                    break
                time.sleep(0.02)
        now = utcnow()
        return RunReport(started_at=now, finished_at=now, new_posts=1, commercial_leads=1, drafts_created=1, notification_status="skipped")


def test_telegram_monitor_job_cycle_and_stop(repo, settings):
    from bidloom.telegram.store import bootstrap_telegram_sources

    store = TelegramSourceStore(repo)
    # Default channels are seeded once; after the user deletes them they do not come back.
    assert bootstrap_telegram_sources(settings, repo) == 1
    for s in store.list_sources():
        store.remove_source(s.id)
    assert bootstrap_telegram_sources(settings, repo) == 0
    # No sources -> refuses to start with a clear message.
    job0 = TelegramMonitorJob(repo, pipeline_factory=lambda _s, _r: _FakeMonitorPipeline(), settings_loader=lambda _r: settings)
    ok, msg = job0.start(notify=False)
    assert ok is False and "источник" in msg.lower()

    store.add_source(username="demo_channel", title="Demo")
    fake_pipe = _FakeMonitorPipeline(delay=0.15)
    job = TelegramMonitorJob(repo, pipeline_factory=lambda _s, _r: fake_pipe, settings_loader=lambda _r: settings)
    ok, msg = job.start(notify=False)
    assert ok is True and "Мониторинг" in msg
    deadline = time.time() + 5
    while time.time() < deadline and job.status()["cycles"] < 1:
        time.sleep(0.05)
    st = job.status()
    assert job.is_running() and st["status"] == "running" and st["cycles"] >= 1
    assert "новых: 1" in st["last_summary"] and st["last_cycle_at"] is not None
    stopped, stop_msg = job.request_stop()
    assert stopped and "Останавливаю" in stop_msg
    job.wait(5)
    st2 = job.status()
    assert not job.is_running() and st2["status"] == "stopped"
    assert job.request_stop()[0] is False

    # Failing cycle is recorded, loop continues, stop works.
    failing = _FakeMonitorPipeline(fail=True)
    job2 = TelegramMonitorJob(repo, pipeline_factory=lambda _s, _r: failing, settings_loader=lambda _r: settings)
    assert job2.start(notify=False)[0] is True
    deadline = time.time() + 5
    while time.time() < deadline and job2.status()["failures"] < 1:
        time.sleep(0.05)
    assert "fake monitor failure" in job2.status()["last_summary"]
    assert any("fake monitor failure" in e["message"] for e in repo.list_events(20, errors_only=True))
    job2.request_stop()
    job2.wait(5)


# ---------------------------------------------------------------------------
# Frozen / %APPDATA% data paths + settings
# ---------------------------------------------------------------------------

@pytest.mark.skipif(sys.platform != "win32", reason="Windows %APPDATA% path semantics")
def test_appdata_paths_for_frozen_mode(monkeypatch, tmp_path):
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    monkeypatch.setenv("BIDLOOM_USE_APPDATA", "1")
    monkeypatch.delenv("BIDLOOM_DATA_ROOT", raising=False)
    monkeypatch.delenv("BIDLOOM_ENV_PATH", raising=False)
    root = app_data_root()
    assert root == tmp_path / "Roaming" / "Bidloom"
    assert resolve_env_path() == root / ".env"
    s = Settings(_env_file=None)
    assert s.resolved_data_dir == root / "data"
    assert s.resolved_db_path == root / "data" / "bidloom.db"
    assert s.resolved_sources_config_path == root / "config" / "sources.json"
    assert s.resolved_telegram_session == root / "data" / "telegram_bidloom"
    s.ensure_dirs()
    assert s.resolved_db_path.parent.exists() and s.resolved_sources_config_path.exists()
    cfg = json.loads(s.resolved_sources_config_path.read_text(encoding="utf-8"))
    assert "telegram" in cfg and "discovery" in cfg["telegram"]
    db = Database(s.resolved_db_path)
    with db.connect() as conn:
        tables = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert {"telegram_sources", "telegram_keywords", "telegram_messages"} <= tables
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 5
    # Session/db live outside the project/bundle directory.
    assert root in s.resolved_telegram_session.parents and root in s.resolved_db_path.parents


def test_telegram_runtime_settings_bounds(repo, settings):
    from bidloom.config import live_settings, save_config_overrides

    save_config_overrides(repo, {
        "telegram_history_days": 999, "telegram_check_interval_minutes": 0,
        "telegram_limit_per_source": 5000, "telegram_min_lead_score": 150,
    })
    live = live_settings(repo)
    assert live.telegram_history_days == 365
    assert live.telegram_check_interval_minutes == 1
    assert live.telegram_limit_per_source == 1000
    assert live.telegram_min_lead_score == 100.0
