"""CLI: run, dry-run, ingest-archive, status.

Запуск без сервера: GitHub Actions вызывает `python -m app.cli run` по cron.
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

from app.config import Settings
from app.errors import AppError, LLMQuotaError

log = logging.getLogger("app")


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def cmd_run(args: argparse.Namespace) -> int:
    settings = Settings.load()
    setup_logging(settings.log_level)
    from app.orchestrator import Orchestrator

    orch = Orchestrator(settings)
    try:
        result = orch.run_once(force=args.force)
        if settings.dry_run:
            print(_render_dry_run(result))
        else:
            print(f"Отправлено частей: {len(result.parts)} за {result.day}")
        return 0
    except RuntimeError as exc:
        log.error("%s", exc)
        return 2
    except LLMQuotaError as exc:
        log.error("Оплата: %s", exc)
        return 3
    except AppError as exc:
        log.error("%s", exc)
        return 1
    finally:
        orch.close()


def cmd_ingest_archive(args: argparse.Namespace) -> int:
    settings = Settings.load()
    setup_logging(settings.log_level)
    settings.require_llm()
    from app.archive import ingest_archive
    from app.deepseek import DeepSeekClient

    archive_dir = Path(args.dir or settings.config_dir.parent / "archive" / "november_2026")
    out = settings.state_dir / "archive_profile.md"
    with DeepSeekClient(settings.deepseek_api_key, settings.deepseek_base_url,
                        settings.deepseek_model, settings.deepseek_fallback_model) as client:
        result = ingest_archive(archive_dir, client, out)
    print(f"Импорт архива: {result}")
    return 0


def cmd_status(_: argparse.Namespace) -> int:
    settings = Settings.load()
    setup_logging(settings.log_level)
    from app.store import Store

    store = Store(settings.state_dir / "intel.db")
    try:
        today = datetime.now().date().isoformat()
        status = store.digest_status(today) or "выпуска нет"
        sent = store.digest_sent_on(today)
        print(f"Дата: {today}")
        print(f"Статус выпуска: {status}")
        print(f"Отправлен сегодня: {'да' if sent else 'нет'}")
        print(f"Модель: {settings.deepseek_model}")
        print(f"Часовой пояс: {settings.timezone}, время: {settings.daily_send_time}")
        print(f"DRY_RUN: {settings.dry_run}")
        print(f"Ключ DeepSeek: {'задан' if settings.deepseek_api_key else 'НЕ задан'}")
        print(f"Telegram: {'настроен' if settings.telegram_bot_token and settings.telegram_chat_id else 'не настроен'}")
    finally:
        store.close()
    return 0


def _render_dry_run(result) -> str:
    bar = "=" * 60
    out = [bar, f"DRY RUN — выпуск за {result.day} не отправлен", bar,
           f"Сюжетов: {result.stories}, материалов: {result.articles}",
           f"Токенов: {result.input_tokens} входа / {result.output_tokens} выхода",
           f"Частей: {len(result.parts)}", bar]
    for idx, part in enumerate(result.parts, start=1):
        out.append(f"\n--- Часть {idx} ({len(part)} символов) ---\n{part}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="daily-intel", description="DAILY INTELLIGENCE KZ")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Собрать выпуск и отправить (если DRY_RUN=false)")
    p_run.add_argument("--force", action="store_true", help="Игнорировать проверку уже отправленного выпуска")
    p_run.set_defaults(func=cmd_run)

    p_arch = sub.add_parser("ingest-archive", help="Проанализировать архив прошлых выпусков")
    p_arch.add_argument("--dir", help="Папка архива (по умолчанию archive/november_2026)")
    p_arch.set_defaults(func=cmd_ingest_archive)

    p_status = sub.add_parser("status", help="Показать состояние")
    p_status.set_defaults(func=cmd_status)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
