from __future__ import annotations

import time
from datetime import timedelta

from bidloom.models import FetchResult, LeadFilters, LeadStatus
from bidloom.notifier import TelegramNotifier
from bidloom.pipeline import CollectionPipeline, RunReport
from bidloom.scheduler import (
    KEY_LAST_REPORT,
    KEY_NEXT_RUN,
    SchedulerService,
)
from bidloom.services import regenerate_reply
from bidloom.sources.base import SourceAdapter
from bidloom.utils import utcnow


class FakeAdapter(SourceAdapter):
    key = "fake"
    label = "Fake source"
    kind = "test"

    def __init__(self, settings, posts, *, status="ok", error=None):
        super().__init__(settings, {"enabled": True})
        self.posts = posts
        self.status = status
        self.error = error
        self.calls = 0

    def fetch(self, *, limit=None) -> FetchResult:
        self.calls += 1
        return FetchResult(source=self.key, posts=list(self.posts), status=self.status, error=self.error, raw_count=len(self.posts), notes=[])


HOT = "Ищу исполнителя для разработки Telegram-бота с оплатой. Бюджет: 45 000 ₽. Срочно, сегодня! Нужно принимать заказы и отправлять их в Google Sheets. Пишите @buyer_demo"
SEO = "Семантическое ядро для расширения сайта - 900UAH. Нужно собрать и кластеризовать семантическое ядро для сайта."
DISCUSSION = "What is the best Telegram bot framework in 2026? Thoughts?"
SELLER = "Ищу заказы на разработку ботов. Делаю сайты, ботов, скрипты. Портфолио: example.com"


def test_pipeline_end_to_end_with_dedupe_and_replies(repo, settings, make_post):
    posts = [
        make_post(HOT, source="telegram", source_label="Telegram", is_order_listing=True, published_at=utcnow()),
        make_post(SEO, source="freelancehunt", source_label="Freelancehunt", is_order_listing=True, published_at=utcnow()),
        make_post(DISCUSSION, source="hackernews", source_label="Hacker News", published_at=utcnow()),
        make_post(SELLER, source="telegram", source_label="Telegram", published_at=utcnow()),
    ]
    adapter = FakeAdapter(settings, posts)
    pipeline = CollectionPipeline(settings, repo, adapters=[adapter])

    report = pipeline.run(notify=True)
    assert adapter.calls == 1
    assert report.new_posts == 4 and report.analyzed == 4 and report.duplicates == 0
    assert report.commercial_leads == 2  # hot order + SEO listing are commercial; discussion and seller are not
    assert report.errors == 0
    assert report.drafts_created == 1  # only the relevant hot direct lead gets a draft
    assert report.notification_status == "skipped"
    assert report.source_results[0].status == "ok" and report.source_results[0].new_leads == 2
    assert report.top_leads and report.top_leads[0]["reply_draft"] is True
    assert len(repo.recent_runs(5)) == 1
    state = {r["source"]: r for r in repo.source_states()}["fake"]
    assert state["last_status"] == "ok" and state["last_new_posts"] == 4

    # v4: the main `all` view is strict (direct contact, RU/EN, RUB/USD, main sources, fresh 7d).
    strict_cards = repo.query_view("all", min_show=0, best_min=0)
    assert len(strict_cards) == 1 and strict_cards[0].contact.username == "buyer_demo"
    # Hard v5: even legacy bypass flags cannot bring excluded/non-commercial leads
    # back into search — only the valid direct RU/EN order is returned.
    all_cards = repo.search_leads(
        LeadFilters(
            only_ru_en=False, include_unsupported_currency=True, contact_group="all",
            include_limited_sources=True, include_noncommercial=True, fresh_days=None,
        )
    )
    assert [c.id for c in all_cards] == [strict_cards[0].id]
    hot_card = repo.get_lead(strict_cards[0].id)
    assert hot_card.is_commercial and hot_card.direct_contact and hot_card.reply is not None
    assert hot_card.reply.generator == "template" and hot_card.reply.language == "ru"
    assert "Telegram-бота" in hot_card.reply.body
    assert hot_card.reply.body.startswith("Здравствуйте!")

    def card_with(fragment: str):
        with repo.connect() as conn:
            row = conn.execute(
                "SELECT l.id FROM leads l JOIN posts p ON p.id = l.post_id WHERE p.body LIKE ? LIMIT 1",
                (f"%{fragment}%",),
            ).fetchone()
        return repo.get_lead(int(row["id"])) if row else None

    seo_card = card_with("Семантическое ядро")
    assert seo_card.is_commercial and seo_card.reply is None and seo_card.feasibility_score < 0.2
    assert seo_card.source == "freelancehunt"
    with repo.connect() as conn:
        seo_row = conn.execute("SELECT status, excluded_reason FROM leads WHERE id = ?", (seo_card.id,)).fetchone()
    assert seo_row["status"] == "excluded" and seo_row["excluded_reason"] == "source_not_main"
    disc_card = card_with("What is")
    assert disc_card.is_commercial is False and disc_card.reply is None and disc_card.score <= 35
    seller_card = card_with("Ищу заказы")
    assert seller_card.is_commercial is False and seller_card.reply is None

    new_view = repo.query_view("new", min_show=settings.min_score_to_show, best_min=55)
    assert [c.id for c in new_view] == [hot_card.id]
    replies_view = repo.query_view("replies", min_show=settings.min_score_to_show, best_min=55)
    assert [c.id for c in replies_view] == [hot_card.id]
    no_contact_view = repo.query_view("no_contact", min_show=0, best_min=0)
    assert [c.id for c in no_contact_view] == []  # SEO is limited, seller/discussion are not orders

    # Second run with identical data: everything is deduplicated, nothing is re-analyzed or re-drafted.
    report2 = pipeline.run(notify=True)
    assert report2.new_posts == 0 and report2.analyzed == 0 and report2.duplicates == 4
    assert report2.commercial_leads == 0 and report2.drafts_created == 0
    assert len(repo.query_view("all", min_show=0, best_min=0)) == 1

    # Add one genuinely new post: only it is processed. It is an FL.ru marketplace
    # order, so it is excluded from the main pipeline and never gets a draft.
    adapter.posts.append(make_post("Нужен парсер товаров на Python. Бюджет 25 000 ₽. Кто может сделать?", source="fl_ru", source_label="FL.ru", is_order_listing=False))
    report3 = pipeline.run(notify=True)
    assert report3.new_posts == 1 and report3.analyzed == 1 and report3.duplicates == 4 and report3.drafts_created == 0
    assert report3.commercial_leads == 1
    assert report3.source_results[0].duplicates == 4
    # Hard v5: the new FL.ru order is saved as excluded and never shows up in search.
    assert len(repo.query_view("all", min_show=0, best_min=0)) == 1
    assert len(repo.search_leads(LeadFilters(only_ru_en=False, include_unsupported_currency=True, include_limited_sources=True, contact_group="all", include_noncommercial=True, fresh_days=None))) == 1
    with repo.connect() as conn:
        added = conn.execute(
            "SELECT l.status, l.excluded_reason FROM leads l JOIN posts p ON p.id = l.post_id WHERE p.source = 'fl_ru' ORDER BY l.id DESC LIMIT 1"
        ).fetchone()
    assert added["status"] == "excluded" and added["excluded_reason"] == "source_not_main"


def test_pipeline_records_unavailable_source_without_crashing(repo, settings):
    adapter = FakeAdapter(settings, [], status="unavailable", error="Источник временно недоступен")
    pipeline = CollectionPipeline(settings, repo, adapters=[adapter])
    report = pipeline.run(notify=False)
    assert report.source_results[0].status == "unavailable"
    assert report.errors == 1
    assert report.new_posts == 0
    state = {r["source"]: r for r in repo.source_states()}["fake"]
    assert state["last_status"] == "unavailable" and "недоступен" in state["last_error"]
    assert report.notification_status == "skipped"


def test_pipeline_after_restart_does_not_duplicate(repo, settings, make_post):
    post = make_post(HOT, source="telegram", source_label="Telegram", is_order_listing=True)
    first = CollectionPipeline(settings, repo, adapters=[FakeAdapter(settings, [post])]).run(notify=False)
    assert first.new_posts == 1
    # Simulate a new process: new pipeline, new adapter, same DB.
    second = CollectionPipeline(settings, repo, adapters=[FakeAdapter(settings, [post])]).run(notify=False)
    assert second.new_posts == 0 and second.duplicates == 1
    assert len(repo.query_view("all", min_show=0, best_min=0)) == 1


def test_regenerate_reply_service(repo, settings, make_post):
    lead_id, _ = _insert_hot_lead(repo, make_post)
    draft = regenerate_reply(repo, settings, lead_id, use_llm=False)
    assert draft is not None and draft.generator == "template" and draft.language == "ru"
    assert "Telegram-бота" in draft.body
    assert repo.get_lead(lead_id).reply.body == draft.body
    # non-commercial leads are not drafted
    post = make_post(DISCUSSION, source="hackernews", source_label="Hacker News")
    from bidloom.ai.contacts import extract_contacts
    from bidloom.ai.heuristics import analyze_heuristics
    from bidloom.ai.scorer import score_lead

    pid, _ = repo.insert_post(post)
    contact = extract_contacts(post)
    analysis = analyze_heuristics(post, contact)
    lid = repo.save_lead(pid, analysis, score_lead(post, analysis, contact), contact)
    assert regenerate_reply(repo, settings, lid, use_llm=False) is None


def _insert_hot_lead(repo, make_post):
    from bidloom.ai.contacts import extract_contacts
    from bidloom.ai.heuristics import analyze_heuristics
    from bidloom.ai.scorer import score_lead

    post = make_post(HOT, source="telegram", source_label="Telegram", is_order_listing=True)
    pid, _ = repo.insert_post(post)
    contact = extract_contacts(post)
    analysis = analyze_heuristics(post, contact)
    lid = repo.save_lead(pid, analysis, score_lead(post, analysis, contact), contact)
    return lid, post


def test_notifier_sends_digest_only_once_and_marks_leads(repo, settings, make_post, monkeypatch):
    lead_id, post = _insert_hot_lead(repo, make_post)
    notify_settings = settings.model_copy(update={"telegram_notify_bot_token": "123:TEST", "telegram_notify_chat_id": "999", "min_score_to_notify": 50.0})
    notifier = TelegramNotifier(notify_settings, repo)
    sent: list[str] = []
    monkeypatch.setattr(notifier, "send_text", lambda text: (sent.append(text) or (True, None)))
    result = notifier.notify_new_leads()
    assert result.status == "sent" and result.sent_lead_ids == [lead_id] and len(sent) == 1
    text = sent[0]
    assert "Bidloom" in text and "45 000 ₽" in text and post.url in text
    assert "Отправка сообщений — только вручную" in text
    assert repo.get_lead(lead_id).notified_at is not None
    assert repo.recent_notifications()[0]["status"] == "sent"

    again = notifier.notify_new_leads()
    assert again.status == "empty" and again.sent_lead_ids == []
    assert len(sent) == 1


def test_notifier_failure_keeps_lead_unnotified(repo, settings, make_post, monkeypatch):
    lead_id, _ = _insert_hot_lead(repo, make_post)
    notify_settings = settings.model_copy(update={"telegram_notify_bot_token": "123:TEST", "telegram_notify_chat_id": "999", "min_score_to_notify": 50.0})
    notifier = TelegramNotifier(notify_settings, repo)
    monkeypatch.setattr(notifier, "send_text", lambda text: (False, "fake telegram error"))
    result = notifier.notify_new_leads()
    assert result.status == "failed" and result.error == "fake telegram error"
    assert repo.get_lead(lead_id).notified_at is None
    assert repo.recent_notifications()[0]["status"] == "failed"

    unconfigured = TelegramNotifier(settings, repo)
    assert unconfigured.notify_new_leads().status == "skipped"


def test_notifier_digest_omits_unstated_budget_and_respects_length(repo, settings, make_post, monkeypatch):
    # No-budget commercial lead: digest must not invent a budget.
    post = make_post("Ищу исполнителя для разработки Telegram-бота. Нужно принимать заказы. Пишите @buyer_demo", source="telegram", source_label="Telegram", is_order_listing=False)
    from bidloom.ai.contacts import extract_contacts
    from bidloom.ai.heuristics import analyze_heuristics
    from bidloom.ai.scorer import score_lead

    pid, _ = repo.insert_post(post)
    contact = extract_contacts(post)
    analysis = analyze_heuristics(post, contact)
    lead_id = repo.save_lead(pid, analysis, score_lead(post, analysis, contact), contact)
    notify_settings = settings.model_copy(update={"telegram_notify_bot_token": "123:TEST", "telegram_notify_chat_id": "999", "min_score_to_notify": 10.0, "notify_top_n": 1})
    notifier = TelegramNotifier(notify_settings, repo)
    leads = repo.leads_for_notification(10.0, limit=1)
    text, included = notifier.build_digest(leads)
    assert len(included) == 1 and included[0].id == lead_id
    assert "Бюджет:" not in text
    assert len(text) <= 3900


def test_pipeline_sends_telegram_digest_when_configured(repo, settings, make_post, monkeypatch):
    notify_settings = settings.model_copy(update={"telegram_notify_bot_token": "123:TEST", "telegram_notify_chat_id": "999", "min_score_to_notify": 70.0})
    notifier = TelegramNotifier(notify_settings, repo)
    sent: list[str] = []
    monkeypatch.setattr(notifier, "send_text", lambda text: (sent.append(text) or (True, None)))
    post = make_post(HOT, source="telegram", source_label="Telegram", is_order_listing=True)
    pipeline = CollectionPipeline(settings, repo, adapters=[FakeAdapter(settings, [post])], notifier=notifier)
    report = pipeline.run(notify=True)
    assert report.notification_status == "sent" and report.notifications_sent == 1
    assert len(sent) == 1
    card = repo.query_view("new", min_show=20, best_min=55)[0]
    assert card.notified_at is not None
    # Next run: already notified, so no repeat digest.
    report2 = pipeline.run(notify=True)
    assert report2.notifications_sent == 0 and len(sent) == 1


class _FakePipeline:
    def __init__(self, calls):
        self.calls = calls

    def run(self, *, notify=True):
        self.calls.append(notify)
        now = utcnow()
        return RunReport(
            started_at=now,
            finished_at=now,
            duration_ms=5,
            new_posts=2,
            commercial_leads=1,
            high_score_leads=0,
            drafts_created=1,
            errors=0,
            notification_status="skipped",
        )


def test_scheduler_runs_persists_interval_and_stops(repo, settings):
    calls: list[bool] = []
    service = SchedulerService(settings, repo, pipeline_factory=lambda: _FakePipeline(calls))
    try:
        service.set_interval(10)
        assert repo.get_setting("scheduler_interval_minutes") == "10"
        service.start(immediate=True)
        deadline = time.time() + 8.0
        while time.time() < deadline and not calls:
            time.sleep(0.05)
        assert calls == [True]
        # Wait for the job to write its persisted report.
        deadline = time.time() + 5.0
        while time.time() < deadline and not repo.get_setting(KEY_LAST_REPORT):
            time.sleep(0.05)
        report = service.get_last_report()
        assert report is not None and report["new_posts"] == 2 and report["commercial_leads"] == 1
        st = service.status()
        assert st["running"] is True and st["interval_minutes"] == 10 and st["next_run_at"] is not None
        assert repo.get_setting(KEY_NEXT_RUN)

        # Changing interval via another service instance (like the Streamlit process) is picked up.
        other = SchedulerService(settings, repo)
        other.set_interval(15)
        time.sleep(0.4)
        service._sync_job()
        job = service._scheduler.get_job("collect")
        assert job.trigger.interval.total_seconds() == 15 * 60
        assert service.read_interval() == 15
    finally:
        service.stop()
    assert service.running is False
    assert SchedulerService(settings, repo).read_interval() == 15
    assert SchedulerService(settings, repo).status()["running"] is False


def test_scheduler_restart_after_downtime_catches_up(repo, settings):
    calls: list[bool] = []
    service = SchedulerService(settings, repo, pipeline_factory=lambda: _FakePipeline(calls))
    service.set_interval(10)
    # Simulate a missed scheduled run: next_run and last collection are in the past.
    past = (utcnow() - timedelta(hours=2)).isoformat()
    repo.set_setting(KEY_NEXT_RUN, past)
    repo.set_setting("scheduler_last_collection_at", past)
    try:
        service.start(immediate=None)  # auto-detect missed run
        deadline = time.time() + 8.0
        while time.time() < deadline and not calls:
            time.sleep(0.05)
        assert calls == [True]
    finally:
        service.stop()


def test_scheduler_respects_minimum_interval(repo, settings):
    service = SchedulerService(settings, repo)
    assert service.set_interval(0.1) == settings.scheduler_min_interval_minutes
    assert service.set_interval(999999) == 7 * 24 * 60
