from __future__ import annotations

from bidloom.models import FetchResult
from bidloom.sources import flru as flru_module
from bidloom.sources import github_source as gh_module
from bidloom.sources import hackernews as hn_module
from bidloom.sources import reddit_source as reddit_module
from bidloom.sources import rss as rss_module
from bidloom.sources import telegram_source as tg_module
from bidloom.sources.base import SourceHTTPError
from bidloom.sources.flru import FLRuAdapter
from bidloom.sources.freelancehunt import FreelancehuntAdapter
from bidloom.sources.github_source import GitHubAdapter, parse_issue
from bidloom.sources.hackernews import HackerNewsAdapter
from bidloom.sources.reddit_source import RedditAdapter, _is_seller_title, _reddit_post
from bidloom.sources.registry import ADAPTER_ORDER, build_all_adapters, build_enabled_adapters
from bidloom.sources.rss import GenericRSSAdapter
from bidloom.sources.telegram_source import TelegramAdapter, parse_public_preview
from bidloom.sources.web_search import WebSearchAdapter, parse_bing_rss

FL_RSS = """<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0"><channel><title>Заказы на FL.ru</title><link>https://www.fl.ru</link>
<item>
  <title><![CDATA[Разработка Telegram-бота (Бюджет: 25 000 ₽, для всех)]]></title>
  <link>https://www.fl.ru/projects/111/bot.html</link>
  <description><![CDATA[Нужен Telegram-бот для приёма заказов. Пишите в отклике.]]></description>
  <category><![CDATA[Программирование / Python]]></category>
  <pubDate>Mon, 21 Dec 2026 07:00:00 GMT</pubDate>
  <guid>https://www.fl.ru/projects/111/bot.html</guid>
</item>
<item>
  <title><![CDATA[Логотип бренда (для всех)]]></title>
  <link>https://www.fl.ru/projects/112/logo.html</link>
  <description><![CDATA[Создать логотип бренда.]]></description>
  <category><![CDATA[Дизайн / Логотипы]]></category>
  <pubDate>Mon, 21 Dec 2026 06:30:00 GMT</pubDate>
  <guid>https://www.fl.ru/projects/112/logo.html</guid>
</item>
</channel></rss>"""

FH_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Открытые фриланс-проекты на Freelancehunt.com</title><link>https://freelancehunt.com/projects</link>
<item>
  <title>Интеграции API на базе Само-софт - 1000UAH</title>
  <description><![CDATA[Интеграции цен на базе API партнеров. Необходимо знание софта.]]></description>
  <pubDate>Mon, 21 Dec 2026 08:31:18 +0200</pubDate>
  <link>https://freelancehunt.com/project/integratsii-api/1670258.html?utm_source=rss&amp;utm_medium=feed</link>
  <guid>https://freelancehunt.com/project/integratsii-api/1670258.html?utm_source=rss&amp;utm_medium=feed</guid>
  <category><![CDATA[API и интеграции]]></category>
</item>
</channel></rss>"""

TG_PREVIEW = """<!DOCTYPE html><html><head>
<meta property="og:title" content="Фриланс-проекты – Telegram">
</head><body>
<div class="tgme_channel_info"><div class="tgme_channel_info_header_title">Фриланс-проекты</div></div>
<div class="tgme_widget_message_wrap"><div class="tgme_widget_message" data-post="demo_channel/101">
  <div class="tgme_widget_message_text">Ищу исполнителя для разработки Telegram-бота. Бюджет 40 000 ₽. Пишите @buyer_demo</div>
  <a class="tgme_widget_message_date"><time datetime="2026-12-20T10:00:00+00:00"></time></a>
</div></div>
<div class="tgme_widget_message_wrap"><div class="tgme_widget_message" data-post="demo_channel/102">
  <div class="tgme_widget_message_text">Коротко</div>
  <a class="tgme_widget_message_date"><time datetime="2026-12-20T11:00:00+00:00"></time></a>
</div></div>
<div class="tgme_widget_message_wrap"><div class="tgme_widget_message" data-post="demo_channel/103">
  <div class="tgme_widget_message_text">Нужен Python-скрипт для выгрузки отчётов в Excel. Кто может сделать? Бюджет 15 000 ₽.</div>
  <a class="tgme_widget_message_date"><time datetime="2026-12-20T12:00:00+00:00"></time></a>
</div></div>
</body></html>"""


def test_flru_feed_adapter(settings, monkeypatch):
    monkeypatch.setattr(flru_module, "fetch_feed_bytes", lambda *a, **k: FL_RSS.encode("utf-8"))
    adapter = FLRuAdapter(settings, {"enabled": True, "limit": 10})
    result = adapter.fetch(limit=10)
    assert result.status == "ok" and result.raw_count == 2 and len(result.posts) == 2
    first = result.posts[0]
    assert first.source == "fl_ru" and first.is_order_listing is True
    assert first.external_id == "111"
    assert first.title == "Разработка Telegram-бота (Бюджет: 25 000 ₽)"
    assert first.community == "Программирование / Python"
    assert first.published_at is not None and first.published_at.year == 2026
    second = result.posts[1]
    assert second.title == "Логотип бренда"
    assert second.community == "Дизайн / Логотипы"


def test_freelancehunt_feed_adapter(settings, monkeypatch):
    from bidloom.sources import freelancehunt as fh_module

    monkeypatch.setattr(fh_module, "fetch_feed_bytes", lambda *a, **k: FH_RSS.encode("utf-8"))
    adapter = FreelancehuntAdapter(settings, {"enabled": True, "limit": 10, "allow_external_ai": False})
    result = adapter.fetch(limit=10)
    assert result.status == "ok" and len(result.posts) == 1
    post = result.posts[0]
    assert post.source == "freelancehunt" and post.is_order_listing is True
    assert post.external_id == "1670258"
    assert post.allow_external_ai is False
    assert post.title.endswith("1000UAH")
    assert post.community == "API и интеграции"


def test_telegram_public_preview_parser():
    posts, title = parse_public_preview(TG_PREVIEW, username="demo_channel", limit=25)
    assert title == "Фриланс-проекты"
    assert len(posts) == 2  # the 8-char "Коротко" message is skipped
    first = posts[0]
    assert first.url == "https://t.me/demo_channel/101"
    assert first.external_id == "demo_channel/101"
    assert first.published_at is not None and first.published_at.hour == 10
    assert first.author_username is None  # channel username is not a personal contact
    assert "Бюджет 40 000" in first.body
    assert posts[1].url == "https://t.me/demo_channel/103"


def test_telegram_adapter_preview_and_fail_fast(settings, monkeypatch):
    adapter = TelegramAdapter(settings, {"enabled": True, "public_channels": ["demo_channel", "second_channel"], "public_preview": True, "limit_per_channel": 10})
    calls = {"n": 0}

    def fake_get(url, **kwargs):
        calls["n"] += 1
        return TG_PREVIEW

    monkeypatch.setattr(tg_module, "http_get_text", fake_get)
    result = adapter.fetch(limit=10)
    assert result.status == "ok"
    assert len(result.posts) == 2
    assert calls["n"] == 2  # both public channels were requested

    # Network-level timeout must fail fast after the first channel.
    calls["n"] = 0

    def failing_get(url, **kwargs):
        calls["n"] += 1
        raise SourceHTTPError("Сетевая ошибка: ConnectTimeout: timed out")

    monkeypatch.setattr(tg_module, "http_get_text", failing_get)
    bad = adapter.fetch_safe(limit=10)
    assert bad.status == "unavailable"
    assert calls["n"] == 1
    assert "t.me" in (bad.error or "")


def test_github_parse_issue_and_adapter(settings, monkeypatch):
    issue = {
        "id": 42,
        "number": 7,
        "html_url": "https://github.com/acme/shop/issues/7",
        "repository_url": "https://api.github.com/repos/acme/shop",
        "title": "Add WooCommerce integration",
        "body": "We need a developer to integrate WooCommerce with our warehouse. Willing to pay.",
        "created_at": "2026-12-20T09:00:00Z",
        "user": {"login": "buyer", "html_url": "https://github.com/buyer"},
        "labels": [{"name": "help wanted"}],
        "state": "open",
        "comments": 2,
    }
    post = parse_issue(issue, query_label="integration")
    assert post is not None
    assert post.source == "github" and post.author_username == "buyer"
    assert post.author_url == "https://github.com/buyer"
    assert post.community == "acme/shop"
    assert "WooCommerce" in post.body
    assert parse_issue({**issue, "pull_request": {"url": "x"}}) is None

    monkeypatch.setattr(gh_module.time, "sleep", lambda *_: None)
    monkeypatch.setattr(gh_module, "http_get_json", lambda *a, **k: {"items": [issue]})
    adapter = GitHubAdapter(settings, {"enabled": True, "queries": [{"q": "test", "label": "integration"}], "limit_per_query": 5})
    result = adapter.fetch(limit=5)
    assert result.status == "ok" and len(result.posts) == 1
    assert result.notes and "успешных запросов 1 из 1" in result.notes[0]


def test_github_adapter_rate_limit_is_unavailable(settings, monkeypatch):
    def fail(*args, **kwargs):
        raise SourceHTTPError("HTTP 403", 403)

    monkeypatch.setattr(gh_module, "http_get_json", fail)
    adapter = GitHubAdapter(settings, {"enabled": True, "queries": [{"q": "test"}]})
    result = adapter.fetch_safe(limit=5)
    assert result.status == "unavailable"
    assert "GITHUB_TOKEN" in (result.error or "")


def test_reddit_parsing_and_adapter(settings, monkeypatch):
    data = {
        "id": "abc123",
        "title": "[Hiring] Build a Telegram bot",
        "selftext": "Looking for a developer. Budget $300.",
        "permalink": "/r/forhire/comments/abc123/hiring_build_a_telegram_bot/",
        "author": "buyer_reddit",
        "created_utc": 1797750000,
        "score": 3,
        "num_comments": 1,
    }
    post = _reddit_post(data, subreddit="forhire", query=None, via="oauth")
    assert post is not None
    assert post.url.startswith("https://www.reddit.com/r/forhire/comments/abc123/")
    assert post.author_username == "buyer_reddit" and post.community == "r/forhire"
    assert post.author_url == "https://www.reddit.com/user/buyer_reddit"
    deleted = _reddit_post({**data, "author": "[deleted]", "selftext": "[removed]"}, subreddit="forhire", query=None, via="pullpush")
    assert deleted.author_name is None and deleted.body == ""
    assert _is_seller_title("[For Hire] Python dev", ["[for hire]"]) is True
    assert _is_seller_title("[Hiring] Python dev", ["[for hire]"]) is False

    adapter = RedditAdapter(settings, {"enabled": True, "use_pullpush_fallback": True, "pullpush_queries": [{"subreddit": "forhire", "size": 10}]})
    assert settings.reddit_oauth_configured is False
    monkeypatch.setattr(adapter, "_fetch_pullpush", lambda **kwargs: ([post], [], 1))
    result = adapter.fetch()
    assert result.status == "ok" and len(result.posts) == 1
    assert any("PullPush" in n for n in result.notes)

    def failing_fetch(**kwargs):
        raise SourceHTTPError("PullPush timeout")

    monkeypatch.setattr(adapter, "_fetch_pullpush", failing_fetch)
    unavailable = adapter.fetch_safe()
    assert unavailable.status == "unavailable"


def test_hackernews_adapter_filters_noise_and_uses_comment_as_title(settings, monkeypatch):
    hits = [
        {
            "objectID": "1", "comment_text": "We are looking for a developer to build a small internal tool. Willing to pay. Email me at buyer@example.org",
            "author": "buyer_hn", "created_at_i": 1797750000, "story_title": "Ask HN: Freelancer? Seeking freelancer? (December 2026)",
        },
        {
            "objectID": "2", "comment_text": "I think SaaS will pivot to bespoke software and companies will need someone to manage it.",
            "author": "commenter", "created_at_i": 1797750100, "story_title": "Ask HN: Future of AI?",
        },
        {
            "objectID": "3", "comment_text": "SEEKING WORK | Berlin | Telegram bots | Rates: starting from $20 | Contact: https://t.me/seller_demo",
            "author": "seller_hn", "created_at_i": 1797750200, "story_title": "Ask HN: Freelancer? Seeking freelancer? (December 2026)",
        },
    ]
    monkeypatch.setattr(hn_module.time, "sleep", lambda *_: None)
    monkeypatch.setattr(hn_module, "http_get_json", lambda *a, **k: {"hits": hits})
    adapter = HackerNewsAdapter(settings, {"enabled": True, "queries": ["freelancer"], "limit_per_query": 5, "max_age_days": 60})
    result = adapter.fetch(limit=5)
    assert result.status == "ok"
    assert len(result.posts) == 2  # non-commercial rant is filtered out before storage
    first = result.posts[0]
    assert first.external_id == "1"
    assert first.title.startswith("We are looking for a developer")  # not the thread title
    assert first.community.startswith("Ask HN: Freelancer?")
    assert first.author_url == "https://news.ycombinator.com/user?id=buyer_hn"
    assert all(p.external_id != "2" for p in result.posts)

    monkeypatch.setattr(hn_module, "http_get_json", lambda *a, **k: (_ for _ in ()).throw(SourceHTTPError("down")))
    assert adapter.fetch_safe(limit=5).status == "unavailable"


def test_generic_rss_adapter(settings, monkeypatch):
    xml = """<?xml version="1.0"?><rss version="2.0"><channel><title>Forum</title>
    <item><title>Need a Python script</title><link>https://forum.example/t/1</link><description>Looking for someone to write a parser. Budget $100.</description><pubDate>Sun, 20 Dec 2026 10:00:00 GMT</pubDate></item>
    </channel></rss>"""
    monkeypatch.setattr(rss_module.RobotsChecker, "allowed", lambda self, url, user_agent="": True)
    monkeypatch.setattr(rss_module, "fetch_feed_bytes", lambda *a, **k: xml.encode("utf-8"))
    cfg = {"enabled": True, "feeds": [{"url": "https://forum.example/rss", "label": "Forum", "order_listing": False}], "limit_per_feed": 5}
    adapter = GenericRSSAdapter(settings, cfg)
    result = adapter.fetch(limit=5)
    assert result.status == "ok" and len(result.posts) == 1
    assert result.posts[0].source == "rss" and result.posts[0].source_label == "Forum"
    assert result.posts[0].is_order_listing is False

    empty = GenericRSSAdapter(settings, {"enabled": True, "feeds": []})
    skipped = empty.fetch_safe()
    assert skipped.status == "skipped"

    monkeypatch.setattr(rss_module.RobotsChecker, "allowed", lambda self, url, user_agent="": False)
    blocked = adapter.fetch_safe(limit=5)
    assert blocked.status == "unavailable" and "robots.txt" in (blocked.error or "")


def test_web_search_parser_and_disabled_default(settings):
    rss = """<?xml version="1.0"?><rss version="2.0"><channel><title>Bing</title>
    <item><title>Ищу разработчика Telegram-бота</title><link>https://example.org/order/1</link><description>Нужен бот, бюджет 30000 руб.</description></item>
    </channel></rss>"""
    posts = parse_bing_rss(rss.encode("utf-8"), query="ищу разработчика", limit=5)
    assert len(posts) == 1
    assert posts[0].source == "web_search" and posts[0].url == "https://example.org/order/1"
    assert posts[0].external_id.startswith("bing:")
    all_adapters = build_all_adapters(settings)
    assert list(all_adapters.keys()) == ADAPTER_ORDER
    assert len(all_adapters) == 5
    enabled = [a.key for a in build_enabled_adapters(settings)]
    # Hard v5: marketplaces with bids/ratings (FL.ru, Freelancehunt, Freelancer.com)
    # and experimental web_search are not even registered in the runtime pipeline.
    assert set(enabled) == {"telegram", "github", "reddit", "hackernews", "rss"}
    assert not ({"fl_ru", "freelancehunt", "freelancer", "web_search"} & set(all_adapters))


def test_freelancer_feed_adapter(settings, monkeypatch):
    from bidloom.sources import freelancer as freelancer_module
    from bidloom.sources.freelancer import FreelancerAdapter

    rss = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0" xmlns:coop="http://www.google.com/coop/namespace"><channel><title>Freelancer - New Projects</title>
    <item>
      <title>Build a Telegram bot for my shop</title>
      <link>https://www.freelancer.com/projects/telegram-bot/Build-Telegram-Bot-40877723.html</link>
      <description><![CDATA[I need a Telegram bot that accepts orders and sends them to Google Sheets. Budget $300.]]></description>
      <pubDate>Mon, 21 Dec 2026 07:41:16 -0500</pubDate>
      <guid>Freelancer_project_40877723</guid>
      <category><![CDATA[Telegram]]></category>
    </item>
    </channel></rss>"""
    monkeypatch.setattr(freelancer_module, "fetch_feed_bytes", lambda *a, **k: rss.encode("utf-8"))
    adapter = FreelancerAdapter(settings, {"enabled": True, "limit": 10, "allow_external_ai": False})
    result = adapter.fetch(limit=10)
    assert result.status == "ok" and len(result.posts) == 1
    post = result.posts[0]
    assert post.source == "freelancer" and post.is_order_listing is True
    assert post.external_id == "40877723"
    assert post.allow_external_ai is False
    assert post.community == "Telegram"
    assert post.published_at is not None
