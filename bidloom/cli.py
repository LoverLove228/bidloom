"""Command line interface for Bidloom."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import logging.handlers
import sys
import time
from pathlib import Path
from typing import Any

from .analytics import Analytics
from .config import Settings, get_settings
from .db import Database


def _configure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def setup_logging(settings: Settings, *, verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else getattr(logging, settings.log_level.upper(), logging.INFO)
    settings.ensure_dirs()
    log_path = settings.resolved_data_dir / "bidloom.log"
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    try:
        handlers.append(
            logging.handlers.RotatingFileHandler(log_path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        )
    except OSError:
        pass
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=handlers,
        force=True,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("telethon").setLevel(logging.WARNING)
    logging.getLogger("apscheduler").setLevel(logging.WARNING)


def _db(settings: Settings) -> Database:
    settings.ensure_dirs()
    return Database(settings.resolved_db_path)


def cmd_init_db(args: argparse.Namespace, settings: Settings) -> int:
    db = _db(settings)
    print(f"База данных готова: {db.path}")
    return 0


def cmd_collect(args: argparse.Namespace, settings: Settings) -> int:
    from .pipeline import CollectionPipeline

    db = _db(settings)
    only = [s.strip() for s in args.source] if args.source else None
    pipeline = CollectionPipeline(settings, db)
    if only:
        pipeline.adapters = [a for a in pipeline.adapters if a.key in only]
        if not pipeline.adapters:
            print(f"Нет включённых адаптеров для источников: {', '.join(only)}")
            return 2
    print("Запуск сбора публикаций…")
    report = pipeline.run(notify=not args.no_notify)
    print("")
    print(report.summary_text())
    print("")
    print("Источники:")
    for item in report.source_results:
        print(
            f"  - {item.source:14} {item.status:11} получено={item.fetched:3} новых={item.new_posts:3} "
            f"заказов={item.new_leads:3} дублей={item.duplicates:3} {item.duration_ms} мс"
        )
        if item.message:
            print(f"      {item.message[:400]}")
    if report.top_leads:
        print("")
        print("Лучшие новые возможности:")
        for lead in report.top_leads:
            budget = "бюджет указан" if lead.get("budget_stated") else "бюджет не указан"
            print(f"  [{lead['score']:.0f}/100] {lead['source_label']} · {lead['summary'][:140]}")
            print(f"      {budget} · {lead['url']}")
    if report.llm_calls or report.llm_fallbacks:
        print("")
        print(f"Qwen: вызовов {report.llm_calls}, fallback {report.llm_fallbacks}.")
        if report.llm_last_error:
            print(f"  Причина fallback: {report.llm_last_error}")
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2, default=str))
    return 0


def cmd_run_scheduler(args: argparse.Namespace, settings: Settings) -> int:
    from .scheduler import SchedulerService

    db = _db(settings)
    service = SchedulerService(settings, db)
    if args.interval is not None:
        value = service.set_interval(args.interval)
        print(f"Интервал поиска сохранён: {value} мин.")
    immediate: bool | None = True if args.run_now else None
    service.start(immediate=immediate)
    status = service.status()
    print(f"Планировщик запущен. Интервал: {status['interval_minutes']} мин.")
    print(f"Следующий запуск (UTC): {status['next_run_at'].isoformat() if status['next_run_at'] else '—'}")
    print("Остановка: Ctrl+C. Для панели запустите в другом терминале: streamlit run app.py")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nОстанавливаю планировщик…")
    finally:
        service.stop()
    return 0


def cmd_stats(args: argparse.Namespace, settings: Settings) -> int:
    db = _db(settings)
    stats = Analytics(db, settings).stats()
    if args.json:
        print(json.dumps(stats, ensure_ascii=False, indent=2, default=str))
        return 0
    print("Bidloom — статистика")
    print(f"  Публикаций получено:       {stats['total_posts']}")
    print(f"  Проанализировано:          {stats['analyzed_posts']} (ошибок: {stats['error_posts']})")
    print(f"  Коммерческих заказов:      {stats['commercial_leads']} (выполнимых: {stats['relevant_leads']})")
    print(f"  Новых заказов к работе:    {stats['new_orders']}")
    print(f"  Перспективных (≥75):       {stats['strong_leads']} (из них 90+: {stats.get('very_strong_leads', 0)})")
    print(f"  AI-ответов:                {stats['replies']} (отредактировано: {stats['edited_replies']})")
    print(f"  Избранных:                 {stats['favorites']}; обработано: {stats['processed']}; архив: {stats['archived']}; скрыто: {stats.get('hidden_leads', 0)}")
    print(f"  Средний балл (заказов):    {stats['avg_commercial_score']}")
    if stats.get("by_type"):
        print("  Типы публикаций: " + ", ".join(f"{row['type']}={row['count']}" for row in stats["by_type"]))
    if stats["by_source"]:
        print("  По источникам:")
        for row in stats["by_source"]:
            print(f"    {row['label']:28} публикаций={row['posts']:3} заказов={row['commercial']:3} средний балл={row['avg_score']}")
    if stats["evaluated_leads"]:
        f = stats["funnel"]
        print(
            f"  Воронка обратной связи: оценено={f['evaluated']} связано={f['contacted']} ({f['contact_rate']}%) "
            f"ответили={f['replied']} ({f['reply_rate']}%) заказ={f['won']} ({f['win_rate']}%) оплата={f['paid']} ({f['payment_rate']}%)"
        )
    return 0


def cmd_reanalyze(args: argparse.Namespace, settings: Settings) -> int:
    from .services import reanalyze_all

    db = _db(settings)
    print("Повторный анализ сохранённых публикаций (статусы, избранное, ответы и отзывы сохраняются)…")
    counts = reanalyze_all(db, settings, use_llm=not args.no_llm)
    print(
        f"Готово: обработано {counts['analyzed']} из {counts['total']}, коммерческих заказов {counts['commercial']}, "
        f"новых черновиков {counts['drafts']}, ошибок {counts['errors']}."
    )
    return 0


def cmd_backup(args: argparse.Namespace, settings: Settings) -> int:
    db = _db(settings)
    path = db.backup(args.output or None)
    print(f"Резервная копия создана: {path} ({path.stat().st_size / 1024:.1f} КБ)")
    return 0


def cmd_check_sources(args: argparse.Namespace, settings: Settings) -> int:
    from .sources.registry import ADAPTER_ORDER, build_all_adapters

    _db(settings)
    adapters = build_all_adapters(settings)
    print("Адаптеры источников:")
    for key in ADAPTER_ORDER:
        adapter = adapters[key]
        print(f"  - {key:14} [{adapter.kind:11}] {'ВКЛ' if adapter.is_enabled() else 'выкл'} — {adapter.label}")
    if args.live:
        print("\nЖивая проверка (fetch_safe, limit=2):")
        for key in ADAPTER_ORDER:
            adapter = adapters[key]
            if not adapter.is_enabled():
                print(f"  - {key:14} выключен")
                continue
            result = adapter.fetch_safe(limit=2)
            print(f"  - {key:14} {result.status:11} публикаций={len(result.posts)}")
            if result.error:
                print(f"      {result.error[:400]}")
    return 0


def cmd_doctor(args: argparse.Namespace, settings: Settings) -> int:
    from .sources.registry import build_all_adapters

    print(f"Python: {sys.version.split()[0]}")
    print(f"База данных: {settings.resolved_db_path}")
    print(f"Конфиг источников: {settings.resolved_sources_config_path}")
    print(f"Qwen/LLM: {'включена' if settings.llm_enabled else 'выключена'} · model={settings.llm_model} · base={settings.llm_base_url}")
    if settings.llm_enabled and not settings.llm_api_key and "localhost" not in settings.llm_base_url and "127.0.0.1" not in settings.llm_base_url:
        print("  ⚠️  LLM включена, но LLM_API_KEY пуст — скорее всего, будет fallback на эвристику.")
    print(f"Telegram user (Telethon): {'credentials заданы' if settings.telegram_user_configured else 'не настроен'} · сессия={'есть' if settings.resolved_telegram_session.with_suffix('.session').exists() else 'нет'}")
    print(f"Telegram уведомления: {'настроены' if settings.notify_configured else 'не настроены'}")
    print(f"Reddit OAuth: {'настроен' if settings.reddit_oauth_configured else 'не настроен (будет использован PullPush, если включён)'}")
    print(f"GitHub token: {'задан' if settings.github_token else 'не задан (публичный лимит 10 поисковых запросов/мин)'}")
    print(f"Порог показа: {settings.min_score_to_show} · ответы: {settings.min_score_for_reply} · уведомления: {settings.min_score_to_notify}")
    adapters = build_all_adapters(settings)
    enabled = [k for k, a in adapters.items() if a.is_enabled()]
    print(f"Включённые источники: {', '.join(enabled) or 'нет'}")
    return 0


def cmd_login_telegram(args: argparse.Namespace, settings: Settings) -> int:
    if not settings.telegram_user_configured:
        print("Сначала укажите TELEGRAM_API_ID и TELEGRAM_API_HASH в .env (получить: https://my.telegram.org → API development tools).")
        return 2
    try:
        from telethon import TelegramClient
    except ImportError:
        print("Telethon не установлен. Выполните: pip install -r requirements.txt")
        return 2
    settings.ensure_dirs()
    session = str(settings.resolved_telegram_session)
    phone = args.phone or settings.telegram_phone or None

    async def _login() -> None:
        client = TelegramClient(session, int(settings.telegram_api_id), str(settings.telegram_api_hash))
        await client.start(phone=phone)
        try:
            me = await client.get_me()
            print(f"Вход выполнен: {getattr(me, 'first_name', '') or ''} (@{getattr(me, 'username', '') or '—'}). Сессия: {session}.session")
            print("Планировщик и конвейер используют её автоматически. Закрытые чаты не читаются: только публичные username из config/sources.json.")
        finally:
            await client.disconnect()

    try:
        asyncio.run(_login())
    except Exception as exc:
        print(f"Не удалось войти: {type(exc).__name__}: {exc}")
        return 1
    return 0


def cmd_telegram_status(args: argparse.Namespace, settings: Settings) -> int:
    from .telegram.service import TelegramService
    from .telegram.store import TelegramSourceStore, ensure_default_keywords, list_keywords

    db = _db(settings)
    ensure_default_keywords(db)
    service = TelegramService(db)
    st = service.connection_status()
    print(
        f"Telegram API: {'credentials заданы' if st.get('configured') else 'не заданы'} · "
        f"сессия: {'есть' if st.get('session_exists') else 'нет'} · "
        f"авторизация: {'да' if st.get('authorized') else 'нет'}"
    )
    if st.get("error"):
        print(f"  {st['error']}")
    if st.get("user"):
        print(f"  Аккаунт: {st['user'].get('display_name')} (@{st['user'].get('username') or '—'})")
    print(f"Файл сессии: {st.get('session_path')}")
    store = TelegramSourceStore(db)
    sources = store.list_sources()
    print(f"Источники Telegram: {len(sources)} (включено: {sum(1 for s in sources if s.enabled)})")
    for s in sources:
        print(
            f"  - #{s.id} {s.display_name} [{s.kind}] {'вкл' if s.enabled else 'выкл'} status={s.source_status} "
            f"processed={s.processed_messages} matched={s.matched_messages} err={s.last_error or '—'}"
        )
    keywords = list_keywords(db)
    hashtags = sum(1 for k in keywords if k["kind"] == "hashtag")
    phrases = sum(1 for k in keywords if k["kind"] == "phrase")
    print(f"Словарь поиска: {hashtags} хэштегов, {phrases} фраз (включено: {sum(1 for k in keywords if k['enabled'])})")
    return 0


def cmd_telegram_monitor(args: argparse.Namespace, settings: Settings) -> int:
    from .config import live_settings, save_config_overrides
    from .telegram.monitor import TelegramMonitorJob

    db = _db(settings)
    if args.interval is not None:
        saved = save_config_overrides(db, {"telegram_check_interval_minutes": int(args.interval)})
        print(f"Интервал проверки Telegram сохранён: {saved['telegram_check_interval_minutes']} мин.")
    settings = live_settings(db)
    job = TelegramMonitorJob(db)
    ok, message = job.start(notify=not args.no_notify)
    print(message)
    if not ok:
        return 2
    try:
        while job.is_running():
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nОстанавливаю мониторинг Telegram…")
    finally:
        job.request_stop()
        job.wait(20)
    return 0


def cmd_show_learned(args: argparse.Namespace, settings: Settings) -> int:
    from .ai.feedback import FeedbackLearner

    db = _db(settings)
    learner = FeedbackLearner(
        db,
        min_samples=settings.feedback_min_feature_samples,
        max_adjustment=settings.feedback_max_adjustment,
        enabled=settings.feedback_learning_enabled,
    )
    summary = learner.summary()
    print(f"Обучение: {'включено' if summary['enabled'] else 'выключено'} · активных признаков: {summary['learned_features']} из {summary['total_features']}")
    print(f"Положительные: {', '.join(summary['positive']) or '—'}")
    print(f"Отрицательные: {', '.join(summary['negative']) or '—'}")
    if args.reset:
        changed = learner.clear()
        print(f"Статистика обучения очищена; пересчитано записей: {changed}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bidloom", description="Bidloom — поиск клиентов и оплачиваемых задач")
    parser.add_argument("--verbose", action="store_true", help="Подробные логи")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init-db", help="Создать/обновить базу данных")
    p.set_defaults(func=cmd_init_db)

    p = sub.add_parser("collect", help="Один запуск сбора по всем включённым источникам")
    p.add_argument("--source", action="append", help="Только указанный источник (можно несколько)")
    p.add_argument("--no-notify", action="store_true", help="Не отправлять уведомления в Telegram")
    p.add_argument("--json", action="store_true", help="Вывести отчёт в JSON")
    p.set_defaults(func=cmd_collect)

    p = sub.add_parser("run-scheduler", help="Запустить автоматический поиск по расписанию")
    p.add_argument("--interval", type=float, default=None, help="Интервал в минутах (сохраняется в БД)")
    p.add_argument("--run-now", action="store_true", help="Сразу выполнить сбор, затем по расписанию")
    p.set_defaults(func=cmd_run_scheduler)

    p = sub.add_parser("stats", help="Статистика по базе")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("reanalyze", help="Повторно проанализировать сохранённые публикации (после обновления правил)")
    p.add_argument("--no-llm", action="store_true", help="Только локальные правила, без Qwen")
    p.set_defaults(func=cmd_reanalyze)

    p = sub.add_parser("backup", help="Создать резервную копию базы данных")
    p.add_argument("--output", default="", help="Путь к файлу копии (по умолчанию data/backups/...)")
    p.set_defaults(func=cmd_backup)

    p = sub.add_parser("check-sources", help="Показать источники; с --live проверить доступность")
    p.add_argument("--live", action="store_true", help="Реально опросить источники (limit=3)")
    p.set_defaults(func=cmd_check_sources)

    p = sub.add_parser("doctor", help="Проверить конфигурацию без раскрытия секретов")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("login-telegram", help="Интерактивный вход в Telegram через Telethon (официальный API)")
    p.add_argument("--phone", default="", help="Телефон в международном формате (иначе из .env)")
    p.set_defaults(func=cmd_login_telegram)

    p = sub.add_parser("learned", help="Показать/сбросить локально выученные правила")
    p.add_argument("--reset", action="store_true", help="Очистить статистику обучения и пересчитать оценки")
    p.set_defaults(func=cmd_show_learned)

    p = sub.add_parser("telegram-status", help="Статус подключения Telegram, источников и словаря поиска (без секретов)")
    p.set_defaults(func=cmd_telegram_status)

    p = sub.add_parser("telegram-monitor", help="Фоновый мониторинг новых сообщений в Telegram-источниках")
    p.add_argument("--interval", type=int, default=None, help="Интервал проверки в минутах (сохраняется в БД)")
    p.add_argument("--no-notify", action="store_true", help="Не отправлять уведомления в Telegram")
    p.set_defaults(func=cmd_telegram_monitor)

    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_console()
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = get_settings()
    setup_logging(settings, verbose=bool(getattr(args, "verbose", False)))
    try:
        return int(args.func(args, settings) or 0)
    except KeyboardInterrupt:
        print("\nПрервано пользователем.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
