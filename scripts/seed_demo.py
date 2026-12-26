"""Create a synthetic demo database for screenshots and the public sandbox.

All publications, budgets, handles and e-mail addresses below are fictional
and use reserved example domains. Nothing is fetched from the network.
"""
from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bidloom.ai.contacts import extract_contacts
from bidloom.ai.heuristics import analyze_heuristics
from bidloom.ai.scorer import score_lead
from bidloom.config import Settings
from bidloom.db import Database
from bidloom.models import LeadStatus, RawPost
from bidloom.services import prepare_reply_variants

DEMO_POSTS = [
    dict(
        source="github", source_label="GitHub", external_id="demo/orders/101",
        url="https://github.com/example-org/demo-orders/issues/101",
        title="Hiring: Telegram bot for order intake and CRM sync",
        body=(
            "We are looking for a Python developer to build a Telegram bot that accepts orders, "
            "validates customer details and syncs them to a small CRM. Budget is $900. "
            "Please reply in this issue with your estimate and a link to a similar bot."
        ),
        author_name="Demo Founder", author_username="demo-founder", hours_ago=3,
        raw={"demo": True},
    ),
    dict(
        source="github", source_label="GitHub", external_id="demo/shop/218",
        url="https://github.com/example-org/demo-shop/issues/218",
        title="Willing to pay: fix checkout bugs in a Next.js storefront",
        body=(
            "Our checkout occasionally drops the cart on mobile. We need a developer to "
            "debug the Next.js frontend, fix the payment flow and add regression tests. "
            "Budget: $650. Contact: hello@example.com"
        ),
        author_name="Demo Commerce", author_username="demo-commerce", hours_ago=7,
        raw={"demo": True},
    ),
    dict(
        source="github", source_label="GitHub", external_id="demo/data/77",
        url="https://github.com/example-org/demo-data/issues/77",
        title="Willing to pay: Python data pipeline with scheduled reports",
        body=(
            "Looking for a developer to automate a data pipeline in Python. "
            "The script should pull CSV exports, clean duplicates and send a weekly PDF report. "
            "Budget: $700. Write to demo.data@example.com"
        ),
        author_name="Demo Analytics", author_username="demo-analytics", hours_ago=11,
        raw={"demo": True},
    ),
    dict(
        source="hackernews", source_label="Hacker News", external_id="9000101",
        url="https://news.ycombinator.com/item?id=9000101",
        title="Looking for a developer to build an internal booking dashboard",
        body=(
            "Our small studio needs an internal dashboard to manage bookings and invoices. "
            "Preferred stack: FastAPI, PostgreSQL and React. Budget is $1,400. "
            "Reply here or email demo.hn@example.com."
        ),
        author_name="demo_hn", author_username="demo_hn", hours_ago=5,
        raw={"demo": True},
    ),
    dict(
        source="hackernews", source_label="Hacker News", external_id="9000102",
        url="https://news.ycombinator.com/item?id=9000102",
        title="Need a developer for a FastAPI backend",
        body=(
            "We have a working prototype and need a developer to build a production REST API "
            "with authentication, tests and Docker deployment. Budget: $1,200. "
            "Contact: api.demo@example.com"
        ),
        author_name="demo_api", author_username="demo_api", hours_ago=14,
        raw={"demo": True},
    ),
    dict(
        source="telegram", source_label="Telegram", external_id="demo_orders/201",
        url="https://t.me/demo_orders/201",
        title="Ищу разработчика для сайта на WordPress",
        body=(
            "Ищу разработчика для разработки сайта на WordPress для клиники. "
            "Нужны 5 страниц, форма записи и адаптивная версия. Бюджет 80 000 ₽. "
            "Пишите в Telegram: @demo_customer"
        ),
        author_name="Demo Customer", author_username=None, hours_ago=2,
        raw={"demo": True, "chat_username": "demo_orders", "message_id": 201, "chat_kind": "group"},
    ),
    dict(
        source="telegram", source_label="Telegram", external_id="demo_orders/202",
        url="https://t.me/demo_orders/202",
        title="Нужен Telegram-бот для приёма заказов",
        body=(
            "Нужен Telegram-бот для приёма заказов с меню, оплатой и уведомлениями администратору. "
            "Срок — 2 недели, бюджет 60 000 руб. Контакт для связи: @demo_business"
        ),
        author_name="Demo Business", author_username="demo_business", hours_ago=6,
        raw={"demo": True, "chat_username": "demo_freelance", "message_id": 202, "chat_kind": "group"},
    ),
    dict(
        source="telegram", source_label="Telegram", external_id="demo_orders/203",
        url="https://t.me/demo_orders/203",
        title="Looking for a developer to build a Shopify store",
        body=(
            "We need a developer to set up a Shopify storefront for a furniture brand: "
            "theme customization, product import and analytics. Budget: $1,500. "
            "DM @demo_shop_owner"
        ),
        author_name="Demo Shop", author_username="demo_shop_owner", hours_ago=9,
        raw={"demo": True, "chat_username": "demo_freelance", "message_id": 203, "chat_kind": "group"},
    ),
    dict(
        source="rss", source_label="RSS", external_id="demo-rss-301",
        url="https://example.org/demo-feed/vacancies/301",
        title="Нужен сайт для стоматологии на Tilda",
        body=(
            "Нужен сайт для стоматологии на Tilda: 6 страниц, онлайн-запись и подключение аналитики. "
            "Бюджет 90 000 ₽. Отклики направляйте на demo.clinic@example.org"
        ),
        author_name="Demo Clinic", author_username=None, hours_ago=20,
        raw={"demo": True},
    ),
    dict(
        source="reddit", source_label="Reddit", external_id="demo_post_401",
        url="https://www.reddit.com/r/forhire/comments/demo401/",
        title="[Hiring] Python developer for a Telegram bot integration",
        body=(
            "We need a Python developer to connect our Telegram bot with a CRM and a simple admin panel. "
            "Budget: $600. Send a direct message with your portfolio."
        ),
        author_name="u/demo_reddit_client", author_username="demo_reddit_client", hours_ago=16,
        raw={"demo": True},
    ),
]


def main() -> int:
    settings = Settings(llm_enabled=False)
    db_path = settings.resolved_db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    for suffix in ("-wal", "-shm"):
        extra = Path(str(db_path) + suffix)
        if extra.exists():
            extra.unlink()
    repo = Database(db_path)
    repo.init_schema()
    repo.set_setting("demo_sandbox", "1")
    now = datetime.now(UTC)
    created = 0
    for item in DEMO_POSTS:
        data = dict(item)
        hours = data.pop("hours_ago")
        published = now - timedelta(hours=hours)
        post = RawPost(
            **data,
            published_at=published,
            fetched_at=now,
            detected_language="ru" if any("\u0400" <= c <= "\u04ff" for c in data["body"]) else "en",
        )
        post_id, is_new = repo.insert_post(post)
        if not is_new:
            continue
        contact = extract_contacts(post)
        analysis = analyze_heuristics(post, contact)
        breakdown = score_lead(post, analysis, contact)
        lead_id = repo.save_lead(post_id, analysis, breakdown, contact)
        if analysis.is_commercial_request:
            prepare_reply_variants(repo, settings, lead_id, use_llm=False, overwrite=False)
        repo.mark_post_processed(post_id)
        created += 1
        print(f"{post.source:10} {breakdown.total:5.1f} commercial={analysis.is_commercial_request} "
              f"type={analysis.lead_type.value} direct={contact.primary_method} id={lead_id} :: {post.title}")
    # A couple of realistic CRM states for the demo snapshot.
    for lead_id in (2, 4):
        if repo.get_lead(lead_id):
            repo.set_status(lead_id, LeadStatus.PROCESSED)
    if repo.get_lead(3):
        repo.toggle_favorite(3)
    repo.set_setting("feedback_learning_enabled", "false")
    print(f"demo database: {db_path} ({created} posts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
