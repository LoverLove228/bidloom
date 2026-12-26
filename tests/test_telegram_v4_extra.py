# -*- coding: utf-8 -*-
"""Tests for v4 Telegram additions: dialog candidates, source quality gate,
author comments, Telethon dialogs/comments via fake client, service gates."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from telethon.tl.types import Channel, Chat, User

from bidloom.ai.contacts import extract_contacts
from bidloom.telegram.collector import TelegramCollector
from bidloom.telegram.discovery import (
    QUALITY_LABELS,
    candidates_from_dialogs,
    evaluate_source_quality,
)
from bidloom.telegram.gateway import (
    NO_ACCESS_MESSAGE,
    ResolvedChat,
    TelegramFloodWait,
    TelegramGateway,
    TelegramMessageData,
)
from bidloom.telegram.service import TelegramService
from bidloom.telegram.store import (
    TelegramSourceError,
    TelegramSourceStore,
    ensure_default_keywords,
)
from bidloom.utils import utcnow

ORDER_TEXT = (
    "#ищу\nПривет! Ищу разработчика для создания сайта. Нужно сделать сайт с нуля. "
    "Бюджет 145000 рублей. Если есть опыт и интерес, пишите!"
)
NOISE_TEXT = "Погода сегодня отличная, идём гулять в парк после обеда."


# ---------------------------------------------------------------------------
# Discovery: dialog candidates + source quality
# ---------------------------------------------------------------------------

def test_candidates_from_dialogs_only_channels_and_groups():
    dialogs = [
        {"title": "Заказы", "kind": "channel", "username": "orders_chan", "internal_id": 1001, "participants_count": 1500},
        {"title": "Чат заказчиков", "kind": "group", "username": None, "internal_id": 2002, "participants_count": 40},
        {"title": "Дубль", "kind": "channel", "username": "@orders_chan", "internal_id": 1001},
        {"title": "", "kind": "group", "username": "", "internal_id": None},
        "not-a-dict",
        {"title": "Плохой id", "kind": "group", "username": None, "internal_id": "abc"},
    ]
    cands = candidates_from_dialogs(dialogs)
    assert [c.value for c in cands] == ["@orders_chan", "https://t.me/c/2002"]
    assert all(c.origin == "dialogs" for c in cands)
    assert "канал" in cands[0].detail and "1500" in cands[0].detail
    assert "группа" in cands[1].detail and "40" in cands[1].detail


def test_evaluate_source_quality_verdicts():
    keywords = [
        {"value": "#ищу", "kind": "hashtag", "enabled": True},
        {"value": "ищу разработчика", "kind": "phrase", "enabled": True},
        {"value": "нужно сделать", "kind": "phrase", "enabled": True},
    ]
    # access / readability first
    no_access = evaluate_source_quality([ORDER_TEXT, ORDER_TEXT], keywords, kind="group", accessible=False)
    assert no_access["verdict"] == "unsuitable" and no_access["score"] == 0.0
    unreadable = evaluate_source_quality([ORDER_TEXT, ORDER_TEXT], keywords, kind="group", readable=False)
    assert unreadable["verdict"] == "unsuitable" and unreadable["score"] == 0.0
    # empty sample -> review, low score, never recommended
    empty = evaluate_source_quality([], keywords, kind="channel")
    assert empty["verdict"] == "review" and empty["score"] == 20.0 and empty["messages_checked"] == 0
    # dict items are accepted too (e.g. {"text": ...})
    two_orders = evaluate_source_quality(
        [{"text": ORDER_TEXT}, {"text": ORDER_TEXT}, "коротко"], keywords, kind="channel", participants_count=5000
    )
    assert two_orders["verdict"] == "recommended" and two_orders["messages_checked"] == 2 and two_orders["relevant"] == 2
    assert two_orders["relevance_score"] == 1.0 and two_orders["audience"] == 5000
    assert two_orders["verdict_label"] == QUALITY_LABELS["recommended"]
    # 2 relevant out of 8 = 0.25 -> recommended (boundary)
    mixed = [ORDER_TEXT, ORDER_TEXT] + [NOISE_TEXT + f" #{i}" for i in range(6)]
    boundary = evaluate_source_quality(mixed, keywords, kind="group", participants_count=500)
    assert boundary["verdict"] == "recommended" and boundary["relevance_score"] == 0.25
    # 2 relevant out of 9 = 0.22 -> review
    low_ratio = evaluate_source_quality(mixed + [NOISE_TEXT + " #9"], keywords, kind="group")
    assert low_ratio["verdict"] == "review"
    # 1 relevant -> review
    one = evaluate_source_quality([ORDER_TEXT, NOISE_TEXT, NOISE_TEXT], keywords, kind="group")
    assert one["verdict"] == "review" and one["relevant"] == 1
    # 0 relevant and fewer than 5 checked -> weak, not unsuitable
    few_noise = evaluate_source_quality([NOISE_TEXT, NOISE_TEXT], keywords, kind="group")
    assert few_noise["verdict"] == "weak"
    # 5+ non-relevant messages -> unsuitable
    many_noise = evaluate_source_quality([NOISE_TEXT + f" #{i}" for i in range(5)], keywords, kind="channel")
    assert many_noise["verdict"] == "unsuitable"
    # large audience yields a higher score than unknown/tiny audience for the same messages
    big = evaluate_source_quality([ORDER_TEXT, NOISE_TEXT], keywords, kind="channel", participants_count=2000)
    small = evaluate_source_quality([ORDER_TEXT, NOISE_TEXT], keywords, kind="channel", participants_count=10)
    unknown = evaluate_source_quality([ORDER_TEXT, NOISE_TEXT], keywords, kind="channel")
    assert big["score"] > small["score"] and small["score"] > 0 and unknown["score"] > 0
    assert small["audience"] == 10 and unknown["audience"] is None


# ---------------------------------------------------------------------------
# Fake Telethon client for gateway list_dialogs / fetch_author_comments
# ---------------------------------------------------------------------------

class _FakeTelethonClient:
    def __init__(self, *, dialogs=None, entity=None, comments=None, comments_error=None):
        self._dialogs = dialogs or []
        self._entity = entity
        self._comments = comments or []
        self._comments_error = comments_error
        self.comment_calls: list[dict] = []
        self.disconnected = False

    async def connect(self):
        return None

    async def is_user_authorized(self):
        return True

    async def disconnect(self):
        self.disconnected = True

    async def iter_dialogs(self, limit=None):
        for index, dialog in enumerate(self._dialogs):
            if limit is not None and index >= limit:
                break
            yield dialog

    async def get_entity(self, target):
        return self._entity

    async def iter_messages(self, entity, **kwargs):
        self.comment_calls.append(kwargs)
        if self._comments_error is not None:
            raise self._comments_error
        for comment in self._comments:
            yield comment


def _tg_settings(settings, tmp_path: Path):
    tg = settings.model_copy(update={
        "telegram_api_id": 12345,
        "telegram_api_hash": "testhash",
        "telegram_session": str(tmp_path / "tg_sess"),
    })
    tg.ensure_dirs()
    Path(str(tg.resolved_telegram_session) + ".session").write_bytes(b"")
    return tg


def test_gateway_list_dialogs_and_author_comments(settings, tmp_path):
    tg = _tg_settings(settings, tmp_path)
    channel = Channel(id=1001, title="Заказы", photo=None, date=None, broadcast=True, username="orders_chan", participants_count=1500)
    group = Channel(id=2002, title="Чат заказчиков", photo=None, date=None, broadcast=False, megagroup=True, username=None, participants_count=40)
    basic = Chat(id=3003, title="Обычная группа", photo=None, participants_count=7, date=None, version=1)
    user = User(id=42, first_name="Me")
    dialogs = [SimpleNamespace(entity=channel), SimpleNamespace(entity=user), SimpleNamespace(entity=group), SimpleNamespace(entity=basic)]
    client = _FakeTelethonClient(dialogs=dialogs)
    gw = TelegramGateway(tg, client_factory=lambda _path: client)

    listed = gw.list_dialogs(limit=50)
    assert [d["username"] for d in listed] == ["orders_chan", None, None]
    assert [d["kind"] for d in listed] == ["channel", "group", "group"]
    assert listed[0]["participants_count"] == 1500 and listed[0]["is_public"] is True
    assert listed[1]["internal_id"] == 2002 and listed[1]["link"] == "https://t.me/c/2002"
    assert listed[2]["title"] == "Обычная группа"
    assert client.disconnected is True

    # limit bounds how many dialogs are inspected; skipped users do not become results
    client2 = _FakeTelethonClient(dialogs=dialogs)
    gw2 = TelegramGateway(tg, client_factory=lambda _path: client2)
    assert [d["username"] for d in gw2.list_dialogs(limit=2)] == ["orders_chan"]

    # Unconfigured gateway refuses with a clear error
    plain = TelegramGateway(settings.model_copy(update={"telegram_api_id": 0, "telegram_api_hash": ""}))
    with pytest.raises(Exception):
        plain.list_dialogs()

    # Author comments: only the post author's own comments are returned.
    comments = [
        SimpleNamespace(sender_id=777, message="Для связи: @buyer_contact, email buyer@stroyka-msk.ru"),
        SimpleNamespace(sender_id=999, message="Я тоже готов взяться, пишите @other_freelancer"),
        SimpleNamespace(sender_id=777, message="   "),
        SimpleNamespace(sender_id=777, message="Пишите в личку @buyer_contact"),
    ]
    cclient = _FakeTelethonClient(entity=group, comments=comments)
    cgw = TelegramGateway(tg, client_factory=lambda _path: cclient)
    source = SimpleNamespace(username=None, chat_id=2002, internal_id=2002, kind="group", invite_hash=None)
    texts = cgw.fetch_author_comments(source, 500, author_id=777, limit=20)
    assert texts == [
        "Для связи: @buyer_contact, email buyer@stroyka-msk.ru",
        "Пишите в личку @buyer_contact",
    ]
    assert cclient.comment_calls[0]["reply_to"] == 500
    assert all("@other_freelancer" not in t for t in texts)

    # FloodWait is propagated (never swallowed)
    fclient = _FakeTelethonClient(entity=group, comments_error=TelegramFloodWait("FloodWait: 10 с", wait_seconds=10))
    fgw = TelegramGateway(tg, client_factory=lambda _path: fclient)
    with pytest.raises(TelegramFloodWait):
        fgw.fetch_author_comments(source, 500, author_id=777)
    # Disabled/unconfigured gateway simply returns no comments (no network call)
    assert plain.fetch_author_comments(source, 500, author_id=1) == []


# ---------------------------------------------------------------------------
# Collector: author comments appended, FloodWait does not break the scan
# ---------------------------------------------------------------------------

def _group_msg(mid: int, text: str, *, sender_id: int = 777, username="orders_chat") -> TelegramMessageData:
    return TelegramMessageData(
        message_id=mid, text=text, date=utcnow(), chat_title="Чат заказчиков", chat_username=username,
        chat_kind="group", chat_id=2002, internal_id=2002, sender_id=sender_id,
        sender_name="Покупатель", link=f"https://t.me/{username}/{mid}", is_broadcast=False,
    )


class _CommentGateway:
    def __init__(self, messages, comments=None, flood=False):
        self.messages = messages
        self.comments = comments or []
        self.flood = flood
        self.comment_calls: list[dict] = []

    def fetch_messages(self, source, *, limit=100, min_id=0, since=None):
        return list(self.messages[:limit])

    def fetch_author_comments(self, source, message_id, *, author_id=None, limit=20):
        self.comment_calls.append({"message_id": message_id, "author_id": author_id, "limit": limit})
        if self.flood:
            raise TelegramFloodWait("FloodWait: подождите 30 с", wait_seconds=30)
        return list(self.comments)

    def resolve(self, target):
        return ResolvedChat(accessible=True, can_read=True, title="Чат заказчиков", kind="group", username="orders_chat", chat_id=2002, internal_id=2002)


def test_collector_appends_author_comments_and_extracts_contact(repo, settings):
    ensure_default_keywords(repo)
    store = TelegramSourceStore(repo)
    src = store.add_source(username="orders_chat", title="Чат заказчиков", kind="group")
    gw = _CommentGateway(
        [_group_msg(501, "Нужен Telegram-бот для магазина. Бюджет 60 000 рублей. Подробности в комментарии.")],
        comments=["Контакт автора: @buyer_contact, email buyer@stroyka-msk.ru"],
    )
    res = TelegramCollector(repo, settings, gateway=gw).collect_source(src)
    assert res.status == "ok" and len(res.posts) == 1
    assert res.comments_checked == 1 and res.author_comments == 1
    assert "проверено комментариев у сообщений: 1" in res.message and "комментариев автора: 1" in res.message
    post = res.posts[0]
    assert "Комментарий автора: Контакт автора: @buyer_contact, email buyer@stroyka-msk.ru" in post.body
    contact = extract_contacts(post)
    kinds = {m.kind for m in contact.methods}
    assert "telegram" in kinds and "email" in kinds
    assert gw.comment_calls[0]["author_id"] == 777 and gw.comment_calls[0]["message_id"] == 501


def test_collector_comments_floodwait_does_not_break_scan(repo, settings):
    ensure_default_keywords(repo)
    store = TelegramSourceStore(repo)
    src = store.add_source(username="orders_chat", title="Чат заказчиков", kind="group")
    gw = _CommentGateway(
        [
            _group_msg(601, "Ищу разработчика для создания сайта. Бюджет 145000 рублей."),
            _group_msg(602, "Нужен парсер Python для сбора данных. Бюджет 30000 рублей."),
        ],
        flood=True,
    )
    res = TelegramCollector(repo, settings, gateway=gw).collect_source(src)
    assert res.status == "ok" and len(res.posts) == 2  # messages are still ingested
    assert res.comments_checked == 0 and res.author_comments == 0
    assert "FloodWait" in res.message
    assert len(gw.comment_calls) == 1  # after FloodWait, comment reading stops for this scan


def test_collector_does_not_fetch_comments_for_channels(repo, settings):
    ensure_default_keywords(repo)
    store = TelegramSourceStore(repo)
    src = store.add_source(username="demo_channel", title="Канал", kind="channel")
    channel_msg = TelegramMessageData(
        message_id=701, text=ORDER_TEXT, date=utcnow(), chat_title="Канал", chat_username="demo_channel",
        chat_kind="channel", is_broadcast=True, sender_name="Канал", link="https://t.me/demo_channel/701",
    )
    gw = _CommentGateway([channel_msg], comments=["Не должно попасть"])
    res = TelegramCollector(repo, settings, gateway=gw).collect_source(src)
    assert len(res.posts) == 1 and res.comments_checked == 0 and gw.comment_calls == []


# ---------------------------------------------------------------------------
# Service: dialog candidates + quality gate in check_source / check_link
# ---------------------------------------------------------------------------

class _ServiceGateway:
    def __init__(self, messages=None, resolve_result=None, link_result=None, dialogs=None, configured=True, session_exists=True):
        self.messages = messages or []
        self.resolve_result = resolve_result
        self.link_result = link_result
        self.dialogs = dialogs
        self.configured = configured
        self.session_exists = session_exists

    def fetch_messages(self, source, *, limit=100, min_id=0, since=None):
        return list(self.messages[:limit])

    def resolve(self, target):
        return self.resolve_result or ResolvedChat(accessible=True, can_read=True, title="Заказы", kind="channel", username="orders_chan", chat_id=1001, internal_id=1001)

    def check_link(self, link, *, limit=3):
        return self.link_result or {}

    def list_dialogs(self, *, limit=200):
        return list((self.dialogs or [])[:limit])


def _msg(mid: int, text: str, username="orders_chan", kind="channel") -> TelegramMessageData:
    return TelegramMessageData(
        message_id=mid, text=text, date=utcnow(), chat_title="Заказы", chat_username=username,
        chat_kind=kind, link=f"https://t.me/{username}/{mid}", is_broadcast=(kind == "channel"),
    )


def test_service_dialog_candidates(repo, settings):
    ensure_default_keywords(repo)
    gw = _ServiceGateway(dialogs=[
        {"title": "Заказы", "kind": "channel", "username": "orders_chan", "internal_id": 1001, "participants_count": 500},
        {"title": "Чат", "kind": "group", "username": None, "internal_id": 2002},
    ])
    svc = TelegramService(repo, settings_loader=lambda _r: settings, gateway_factory=lambda _s: gw)
    cands = svc.dialog_candidates(limit=50)
    assert [c.value for c in cands] == ["@orders_chan", "https://t.me/c/2002"]
    assert all(c.origin == "dialogs" for c in cands)

    off = _ServiceGateway(configured=False, session_exists=False)
    svc_off = TelegramService(repo, settings_loader=lambda _r: settings, gateway_factory=lambda _s: off)
    with pytest.raises(TelegramSourceError):
        svc_off.dialog_candidates()

    gw.session_exists = False
    with pytest.raises(TelegramSourceError):
        svc.dialog_candidates()


def test_check_source_reports_quality(repo, settings):
    ensure_default_keywords(repo)
    src = TelegramSourceStore(repo).add_source(username="orders_chan", title="Заказы")
    messages = [
        _msg(1, ORDER_TEXT),
        _msg(2, "Нужен Telegram-бот для магазина. Бюджет 60000 рублей."),
        _msg(3, ORDER_TEXT.replace("создания сайта", "создания лендинга")),
        _msg(4, NOISE_TEXT),
        _msg(5, NOISE_TEXT + " Сегодня."),
        _msg(6, NOISE_TEXT + " Завтра."),
    ]
    gw = _ServiceGateway(messages=messages)
    svc = TelegramService(repo, settings_loader=lambda _r: settings, gateway_factory=lambda _s: gw)
    res = svc.check_source(src.id, limit=20)
    assert res["ok"] is True
    quality = res["quality"]
    assert quality["verdict"] == "recommended" and quality["messages_checked"] == 6 and quality["relevant"] == 3
    assert "Качество источника" in res["note"] and "рекомендуется" in res["note"]
    saved = TelegramSourceStore(repo).get_source(src.id)
    assert saved.source_status == "ok" and saved.last_success_at is not None


def test_check_link_quality_gate_blocks_unsuitable_source(repo, settings):
    ensure_default_keywords(repo)
    noise_sample = [{"message_id": i, "text": NOISE_TEXT + f" #{i}", "date": utcnow(), "link": "https://t.me/x/1"} for i in range(5)]
    gw = _ServiceGateway()
    gw.link_result = {
        "accessible": True, "readable": True, "error": None, "kind": "channel", "title": "Шумный канал",
        "username": "noisy_chan", "chat_id": 4004, "internal_id": 4004, "link": "https://t.me/noisy_chan/1",
        "message_id": 1, "message_text": NOISE_TEXT, "message_date": utcnow(), "sender_username": None,
        "sender_name": "Шумный канал", "sample_messages": noise_sample,
    }
    svc = TelegramService(repo, settings_loader=lambda _r: settings, gateway_factory=lambda _s: gw)
    res = svc.check_link("https://t.me/noisy_chan/1")
    assert res["accessible"] is True and res["quality"]["verdict"] == "unsuitable"
    assert res["can_add"] is False
    with pytest.raises(TelegramSourceError):
        svc.add_resolved_source(res["info"])
    assert TelegramSourceStore(repo).find_by_username("noisy_chan") is None

    # Good sample -> recommended, can_add True, source added.
    good_sample = [
        {"message_id": 1, "text": ORDER_TEXT, "date": utcnow(), "link": "https://t.me/good_chan/1"},
        {"message_id": 2, "text": "Нужен Telegram-бот для магазина. Бюджет 60000 рублей.", "date": utcnow(), "link": "https://t.me/good_chan/2"},
        {"message_id": 3, "text": NOISE_TEXT, "date": utcnow(), "link": "https://t.me/good_chan/3"},
    ]
    gw.link_result = {
        "accessible": True, "readable": True, "error": None, "kind": "group", "title": "Good Chat",
        "username": "good_chan", "chat_id": 5005, "internal_id": 5005, "link": "https://t.me/good_chan/1",
        "message_id": 1, "message_text": ORDER_TEXT, "message_date": utcnow(), "sender_username": "buyer",
        "sender_name": "Buyer", "participants_count": 800, "sample_messages": good_sample,
    }
    res2 = svc.check_link("https://t.me/good_chan/1")
    assert res2["quality"]["verdict"] == "recommended" and res2["quality"]["audience"] == 800
    assert res2["can_add"] is True
    added = svc.add_resolved_source(res2["info"])
    assert added.username == "good_chan" and added.kind == "group"


def test_service_dialogs_without_list_dialogs_method(repo, settings):
    ensure_default_keywords(repo)

    class _NoDialogGateway:
        configured = True
        session_exists = True

    gw = _NoDialogGateway()
    svc = TelegramService(repo, settings_loader=lambda _r: settings, gateway_factory=lambda _s: gw)
    with pytest.raises(TelegramSourceError):
        svc.dialog_candidates()
