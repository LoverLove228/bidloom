from __future__ import annotations

from datetime import timedelta

from bidloom.ai.contacts import extract_contacts
from bidloom.ai.feedback import FeedbackLearner, features_for_post
from bidloom.ai.heuristics import analyze_heuristics
from bidloom.ai.scorer import score_lead
from bidloom.analytics import Analytics
from bidloom.models import FeedbackKind, LeadStatus
from bidloom.utils import utcnow


def add_lead(repo, make_post, text, *, source="test", source_label="Test", is_order_listing=False, published_at=None, **kwargs):
    post = make_post(text, source=source, source_label=source_label, is_order_listing=is_order_listing, published_at=published_at, **kwargs)
    post_id, created = repo.insert_post(post)
    assert created
    contact = extract_contacts(post)
    analysis = analyze_heuristics(post, contact)
    breakdown = score_lead(post, analysis, contact)
    lead_id = repo.save_lead(post_id, analysis, breakdown, contact)
    repo.mark_post_processed(post_id)
    return lead_id, post, analysis, breakdown


def test_lead_roundtrip_and_views(repo, make_post):
    now = utcnow()
    new_id, *_ = add_lead(repo, make_post, "Ищу исполнителя для разработки Telegram-бота с оплатой. Бюджет: 60 000 ₽. Срочно, сегодня! Пишите @buyer_demo", published_at=now)
    budget_id, *_ = add_lead(repo, make_post, "Нужен парсер товаров на Python. Бюджет 25 000 ₽. Кто может сделать? Пишите @parser_buyer", published_at=now)
    no_budget_id, *_ = add_lead(repo, make_post, "Ищу разработчика для автоматизации отчётов в Google Sheets. Кто может сделать? Пишите @sheets_buyer", published_at=now)
    discussion_id, *_ = add_lead(repo, make_post, "What is the best Telegram bot framework in 2026? Thoughts?", published_at=now)
    non_it_id, *_ = add_lead(repo, make_post, "Семантическое ядро для расширения сайта - 900UAH. Нужно собрать и кластеризовать семантическое ядро.", source="freelancehunt", source_label="Freelancehunt", is_order_listing=True, published_at=now)

    card = repo.get_lead(new_id)
    assert card is not None
    assert card.is_commercial and card.score > 70
    assert card.budget_stated and card.budget_currency == "RUB"
    assert card.contact.primary_method.startswith("Написать в Telegram: @buyer_demo")
    assert "факты" or card.facts
    assert card.assumptions and card.analyzer == "heuristics"
    assert card.reply is None

    # Views
    new_view = {c.id for c in repo.query_view("new", min_show=20, best_min=55)}
    assert new_id in new_view and budget_id in new_view and no_budget_id in new_view
    assert discussion_id not in new_view
    assert non_it_id not in new_view  # low feasibility + limited marketplace source
    # v4: `all` is strict too — non-commercial and marketplace publications are excluded.
    all_view = {c.id for c in repo.query_view("all", min_show=20, best_min=55)}
    assert all_view == {new_id, budget_id, no_budget_id}
    assert discussion_id not in all_view and non_it_id not in all_view
    budget_view = {c.id for c in repo.query_view("budget", min_show=20, best_min=55)}
    assert new_id in budget_view and budget_id in budget_view
    assert no_budget_id not in budget_view and non_it_id not in budget_view
    urgent_view = {c.id for c in repo.query_view("urgent", min_show=20, best_min=55)}
    assert new_id in urgent_view and budget_id not in urgent_view
    best_view = {c.id for c in repo.query_view("best", min_show=20, best_min=55)}
    assert new_id in best_view
    counts = repo.view_counts(min_show=20, best_min=55)
    assert counts["all"] == 3 and counts["new"] >= 3 and counts["budget"] == 2
    assert counts["ru"] == 3 and counts["budget_rub"] == 2 and counts["no_budget"] == 1 and counts["en"] == 0

    # Statuses / favorites
    repo.toggle_favorite(new_id)
    assert repo.get_lead(new_id).is_favorite is True
    assert new_id in {c.id for c in repo.query_view("favorites", min_show=20, best_min=55)}
    repo.set_status(new_id, LeadStatus.PROCESSED)
    processed = repo.get_lead(new_id)
    assert processed.status == "processed" and processed.processed_at is not None
    assert new_id not in {c.id for c in repo.query_view("new", min_show=20, best_min=55)}
    assert new_id in {c.id for c in repo.query_view("processed", min_show=20, best_min=55)}
    repo.set_status(new_id, LeadStatus.ARCHIVED)
    archived = repo.get_lead(new_id)
    assert archived.status == "archived" and archived.archived_at is not None
    assert new_id in {c.id for c in repo.query_view("archive", min_show=20, best_min=55)}
    repo.set_status(new_id, LeadStatus.NEW)
    restored = repo.get_lead(new_id)
    assert restored.status == "new" and restored.processed_at is None and restored.archived_at is None

    # Search and sorting
    found = repo.query_view("all", search="парсер", min_show=20, best_min=55)
    assert [c.id for c in found] == [budget_id]
    by_date = repo.query_view("all", sort="date", min_show=20, best_min=55, limit=2)
    assert len(by_date) == 2


def test_reply_save_edit_and_regenerate(repo, make_post):
    lead_id, *_ = add_lead(repo, make_post, "Ищу исполнителя для разработки Telegram-бота. Бюджет: 40 000 ₽. Пишите @buyer_demo")
    draft = repo.save_reply(lead_id, "ru", "Первый черновик", "template")
    assert draft.is_user_edited is False
    kept = repo.save_reply(lead_id, "ru", "Не должен перезаписать", "template", only_if_absent=True)
    assert kept.body == "Первый черновик"
    edited = repo.save_reply(lead_id, "ru", "Отредактированный текст", "manual-edit", is_user_edited=True)
    assert edited.body == "Отредактированный текст" and edited.is_user_edited is True
    regenerated = repo.save_reply(lead_id, "ru", "Новый сгенерированный", "template")
    assert regenerated.body == "Новый сгенерированный" and regenerated.is_user_edited is False
    card = repo.get_lead(lead_id)
    assert card.reply is not None and card.reply.body == "Новый сгенерированный"
    assert lead_id in {c.id for c in repo.query_view("replies", min_show=20, best_min=55)}


def test_feedback_learning_adjusts_ranking_and_rescores(repo, make_post):
    fl_leads = []
    for i in range(3):
        lead_id, post, analysis, _ = add_lead(
            repo, make_post,
            f"Ищу исполнителя для автоматизации парсинга товаров на Python. Нужен парсер каталога и выгрузка в Excel. Вариант {i}. Пишите @buyer_{i}",
            source="fl_ru", source_label="FL.ru", is_order_listing=True,
        )
        fl_leads.append((lead_id, post, analysis))
    bad_leads = []
    for i in range(3):
        lead_id, post, analysis, _ = add_lead(
            repo, make_post,
            f"Семантическое ядро и продвижение сайта для магазина. Вариант {i}. Бюджет 2 000 грн. Нужно собрать ядро и кластеризовать запросы.",
            source="freelancehunt", source_label="Freelancehunt", is_order_listing=True,
        )
        bad_leads.append((lead_id, post, analysis))

    learner = FeedbackLearner(repo, min_samples=2, max_adjustment=12.0, enabled=True)
    # Before feedback: no adjustment and no learned features.
    assert learner.adjustment_for(repo.get_lead(fl_leads[0][0])) == 0.0
    assert learner.describe() == []

    good_features = set(features_for_post(fl_leads[0][1], fl_leads[0][2]))
    assert "source:fl_ru" in good_features and "service:parser" in good_features
    bad_features = set(features_for_post(bad_leads[0][1], bad_leads[0][2]))
    assert "source:freelancehunt" in bad_features

    res_good = learner.apply_feedback(repo.get_lead(fl_leads[0][0]), FeedbackKind.SUITABLE, "реальный заказ")
    res_good2 = learner.apply_feedback(repo.get_lead(fl_leads[1][0]), FeedbackKind.SUITABLE)
    res_bad = learner.apply_feedback(repo.get_lead(bad_leads[0][0]), FeedbackKind.UNSUITABLE, "не наш профиль")
    res_bad2 = learner.apply_feedback(repo.get_lead(bad_leads[1][0]), FeedbackKind.UNSUITABLE)

    assert res_good.feedback.note == "реальный заказ"
    # One sample is below min_samples, so no weights change yet; after the second
    # positive sample the adjustment becomes active and existing scores are recalculated.
    assert res_good.adjustment_now == 0.0
    assert res_good2.adjustment_now > 0
    assert res_good2.rescored, "existing scores must be recalculated when weights change"
    assert res_bad2.adjustment_now < 0

    good_card = repo.get_lead(fl_leads[0][0])
    bad_card = repo.get_lead(bad_leads[0][0])
    assert good_card.feedback_adjustment > 0
    assert bad_card.feedback_adjustment < 0
    assert good_card.score > good_card.base_score
    assert bad_card.score < bad_card.base_score
    assert len(bad_card.feedback) == 1 and bad_card.feedback[0].kind == FeedbackKind.UNSUITABLE

    # New (unseen) posts inherit the learned adjustment.
    new_good_post = make_post("Ищу исполнителя для автоматизации парсинга товаров на Python. Нужен парсер каталога и выгрузка в Excel. Пишите @new_buyer", source="fl_ru", source_label="FL.ru", is_order_listing=True)
    new_good_analysis = analyze_heuristics(new_good_post, extract_contacts(new_good_post))
    assert learner.adjustment_for_post(new_good_post, new_good_analysis) > 0
    new_bad_post = make_post("Нужно семантическое ядро и продвижение сайта. Соберём запросы и кластеризуем.", source="freelancehunt", source_label="Freelancehunt", is_order_listing=True)
    new_bad_analysis = analyze_heuristics(new_bad_post, extract_contacts(new_bad_post))
    assert learner.adjustment_for_post(new_bad_post, new_bad_analysis) < 0

    rows = {r["feature"]: r for r in learner.describe()}
    assert rows["source:fl_ru"]["good"] == 2 and rows["source:fl_ru"]["contribution"] > 0
    assert rows["source:freelancehunt"]["bad"] == 2 and rows["source:freelancehunt"]["contribution"] < 0
    summary = learner.summary()
    assert summary["learned_features"] >= 2
    assert summary["positive"] and summary["negative"]

    changed = learner.clear()
    assert changed >= 1
    assert learner.describe() == []
    assert repo.get_lead(fl_leads[0][0]).feedback_adjustment == 0.0
    assert repo.get_lead(bad_leads[0][0]).feedback_adjustment == 0.0


def test_feedback_disabled_records_but_does_not_learn(repo, make_post):
    lead_id, *_ = add_lead(repo, make_post, "Ищу исполнителя для разработки Telegram-бота. Бюджет: 30 000 ₽. Пишите @buyer_demo")
    learner = FeedbackLearner(repo, enabled=False)
    res = learner.apply_feedback(repo.get_lead(lead_id), FeedbackKind.WON)
    assert res.feedback.kind == FeedbackKind.WON
    assert res.adjustment_now == 0.0
    assert repo.list_feature_stats() == []
    assert "обучение отключено" in res.note.lower()


def test_analytics_funnel_and_counts(repo, make_post):
    now = utcnow()
    lead1, *_ = add_lead(repo, make_post, "Ищу исполнителя для разработки Telegram-бота. Бюджет: 60 000 ₽. Срочно! Пишите @buyer_one", source="telegram", source_label="Telegram", published_at=now)
    lead2, *_ = add_lead(repo, make_post, "Нужен парсер на Python. Бюджет 20 000 ₽. Пишите @buyer_two", source="fl_ru", source_label="FL.ru", published_at=now)
    lead3, *_ = add_lead(repo, make_post, "What is the best bot framework? Thoughts?", source="hackernews", source_label="Hacker News", published_at=now)
    repo.save_reply(lead1, "ru", "Черновик", "template")
    repo.toggle_favorite(lead1)
    learner = FeedbackLearner(repo)
    learner.apply_feedback(repo.get_lead(lead1), FeedbackKind.CONTACTED)
    learner.apply_feedback(repo.get_lead(lead1), FeedbackKind.REPLIED)
    learner.apply_feedback(repo.get_lead(lead1), FeedbackKind.WON)
    learner.apply_feedback(repo.get_lead(lead1), FeedbackKind.PAID)
    learner.apply_feedback(repo.get_lead(lead2), FeedbackKind.SUITABLE)
    stats = Analytics(repo).stats()
    # Hard v5: FL.ru is excluded from statistics, its feedback is ignored too.
    assert stats["total_posts"] == 2
    assert stats["commercial_leads"] == 1
    assert stats["relevant_leads"] == 1
    assert stats["replies"] == 1
    assert stats["favorites"] == 1
    assert stats["evaluated_leads"] == 1
    f = stats["funnel"]
    assert f["contacted"] == 1 and f["replied"] == 1 and f["won"] == 1 and f["paid"] == 1
    assert f["contact_rate"] == 100.0
    assert len(stats["by_day"]) == 14
    assert sum(stats["score_histogram"].values()) == 1
    assert {row["source"] for row in stats["by_source"]} == {"telegram", "hackernews"}
    assert stats["by_service"]
