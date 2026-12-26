from __future__ import annotations

from bidloom.ai.contacts import extract_contacts
from bidloom.contact_policy import evaluate_contact
from bidloom.utils import canonicalize_url, content_hash, hamming_distance, simhash64


def test_canonicalize_url_removes_tracking_and_normalizes():
    a = "http://www.Example.com/projects/123/?utm_source=rss&utm_medium=feed&b=2&a=1#frag"
    b = "https://example.com/projects/123?a=1&b=2"
    assert canonicalize_url(a) == b
    assert canonicalize_url("https://example.com/") == "https://example.com/"
    assert canonicalize_url("https://example.com/x/") == "https://example.com/x"


def test_insert_post_deduplicates_by_canonical_url_and_external_id(repo, make_post):
    p1 = make_post("Нужен Telegram-бот. Бюджет 30000 ₽", external_id="1", url="https://example.test/p/1?utm_source=a")
    id1, created1 = repo.insert_post(p1)
    assert created1 is True

    p2 = make_post("Нужен Telegram-бот. Бюджет 30000 ₽", external_id="2", url="https://example.test/p/1?utm_source=b")
    id2, created2 = repo.insert_post(p2)
    assert created2 is False and id2 == id1

    p3 = make_post("Совсем другой текст про парсер", external_id="1", url="https://example.test/other")
    id3, created3 = repo.insert_post(p3)
    assert created3 is False and id3 == id1


def test_insert_post_deduplicates_by_content_hash_and_near_duplicate(repo, make_post):
    text = "Ищу разработчика для создания Telegram-бота с интеграцией оплаты и админкой. Бюджет 50000 рублей. Срочно!"
    p1 = make_post(text, source="fl_ru", external_id="a", url="https://example.test/a")
    id1, created1 = repo.insert_post(p1)
    assert created1

    # Same content, different URL and source -> content hash duplicate.
    p2 = make_post(text, source="telegram", external_id="b", url="https://example.test/b")
    id2, created2 = repo.insert_post(p2)
    assert created2 is False and id2 == id1

    # Slight change -> SimHash/Jaccard near duplicate.
    p3 = make_post(text + " Пишите в личку.", source="freelancehunt", external_id="c", url="https://example.test/c")
    id3, created3 = repo.insert_post(p3)
    assert created3 is False and id3 == id1

    # Distinct publication -> stored.
    p4 = make_post("Нужно настроить выгрузку товаров из 1С в Excel каждое утро.", source="fl_ru", external_id="d", url="https://example.test/d")
    id4, created4 = repo.insert_post(p4)
    assert created4 is True and id4 != id1


def test_simhash_distance_basics():
    a = simhash64("Ищу разработчика для создания телеграм бота с оплатой")
    b = simhash64("Ищу разработчика для создания телеграм бота с оплатой")
    c = simhash64("Совсем другой текст про дизайн логотипа и баннеров")
    assert hamming_distance(a, b) == 0
    assert hamming_distance(a, c) > 4
    assert len(a) == 16
    assert simhash64("") == ""
    assert content_hash("A", "B") == content_hash("a ", "b")


def test_contact_extraction_public_only(make_post):
    post = make_post(
        "Нужен бот. Пишите @buyer_demo, https://t.me/another_buyer или на hello@buyer-company.ru. Телефон +7 999 123-45-67 не указываю.",
        author_name="Иван",
        author_username="ivan_public",
        author_url="https://example.test/u/ivan_public",
        url="https://example.test/post/1",
    )
    contact = extract_contacts(post)
    kinds = [m.kind for m in contact.methods]
    assert kinds[0] == "telegram"
    assert contact.primary_method.startswith("Написать в Telegram: @")
    values = {m.value.lower() for m in contact.methods}
    assert "@buyer_demo" in values and "@another_buyer" in values
    assert "hello@buyer-company.ru" in values
    # v4: a generic profile link is not a contact method; only Telegram/Reddit
    # author profiles count (and the extracted profile_url is still exposed).
    assert "ivan_public" not in values
    assert contact.profile_url == "https://example.test/u/ivan_public"
    assert not any(m.kind == "profile" for m in contact.methods)
    assert any(m.kind == "reply" and m.url == "https://example.test/post/1" for m in contact.methods)
    all_values = " ".join(values)
    assert "999" not in all_values and "+7" not in all_values
    assert contact.author_name == "Иван"


def test_private_invites_are_not_contacts(make_post):
    post = make_post("Вступайте в закрытый чат https://t.me/+AbCdEf123 и https://t.me/joinchat/XYZ. Связь только в комментариях.", source="telegram", source_label="Telegram", url="https://t.me/demo/10")
    contact = extract_contacts(post)
    assert not any(m.kind == "telegram" for m in contact.methods)
    assert not any(m.kind == "email" for m in contact.methods)
    assert contact.methods[0].kind == "reply"
    # v4: a Telegram broadcast-channel post has no confirmed direct contact.
    assert contact.reply_possible is False
    assert contact.primary_method == "Прямой контакт не указан — открыть публикацию"
    assert contact.contact_status == "not_found"
    assert contact.contactability <= 0.2
    assert evaluate_contact(post.source, contact).direct_contact is False

    # A public Telegram group message from an author does allow a direct reply/profile.
    group_post = make_post(
        "Ищу разработчика. Обсудим в комментариях.", source="telegram", source_label="Telegram",
        url="https://t.me/orders_chat/10", raw={"chat_kind": "group"},
    )
    group_contact = extract_contacts(group_post)
    assert group_contact.reply_possible is True
    assert group_contact.contact_status == "reply"
    assert evaluate_contact(group_post.source, group_contact).direct_contact is True


def test_deleted_author_is_not_used(make_post):
    post = make_post("Looking for a developer to fix a parser. Reply here.", source="reddit", author_name="[deleted]", author_username="[deleted]", author_url="https://reddit.com/user/deleted", url="https://reddit.com/r/x/comments/1")
    contact = extract_contacts(post)
    assert contact.author_name is None
    assert not any(m.kind == "profile" for m in contact.methods)
    assert contact.methods[0].kind == "reply"


def test_marketplace_order_has_reply_method(make_post):
    post = make_post("Нужен Telegram-бот. Бюджет 30000 ₽", source="fl_ru", source_label="FL.ru", url="https://www.fl.ru/projects/1/x.html")
    contact = extract_contacts(post)
    assert contact.methods[0].kind == "reply"
    # v4: FL.ru is a limited marketplace (bids/ratings), never a direct contact.
    assert contact.primary_method == "Прямой контакт не указан — открыть публикацию"
    assert "FL.ru" not in contact.primary_method
    assert evaluate_contact(post.source, contact).direct_contact is False
    assert evaluate_contact(post.source, contact).platform_limited is True
    assert contact.contactability <= 0.5
