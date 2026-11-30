"""Проверка окружения: ключи, часовой пояс, Telegram, DeepSeek.

Запуск: python scripts/healthcheck.py
Не печатает секреты — только «задан / не задан».
"""
from __future__ import annotations

import sys
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings  # noqa: E402


def main() -> int:
    settings = Settings.load()
    ok = True
    print(f"Часовой пояс: {settings.timezone}", end=" — ")
    try:
        ZoneInfo(settings.timezone)
        print("ok")
    except Exception:
        print("ОШИБКА: неизвестный часовой пояс")
        ok = False

    print(f"Модель: {settings.deepseek_model} (резерв: {settings.deepseek_fallback_model})")
    print(f"Ключ DeepSeek: {'задан' if settings.deepseek_api_key else 'НЕ задан'}")

    if settings.deepseek_api_key:
        from app.deepseek import DeepSeekClient
        try:
            with DeepSeekClient(settings.deepseek_api_key, settings.deepseek_base_url) as client:
                results = client.search("Kazakhstan economy", count=1)
            print(f"Search API: {'ok, результатов ' + str(len(results)) if results is not None else 'без ответа'}")
        except Exception as exc:  # noqa: BLE001
            print(f"Search API: ОШИБКА — {exc}")
            ok = False

    tg_ready = bool(settings.telegram_bot_token and settings.telegram_chat_id)
    print(f"Telegram: {'настроен' if tg_ready else 'НЕ настроен'}")
    if settings.telegram_bot_token:
        from app.delivery.telegram import TelegramClient
        try:
            with TelegramClient(settings.telegram_bot_token, settings.telegram_chat_id or "0") as tg:
                me = tg.get_me()
            print(f"Бот: @{me.get('username', '?')}")
        except Exception as exc:  # noqa: BLE001
            print(f"Бот: ОШИБКА — {exc}")
            ok = False

    print(f"DRY_RUN: {settings.dry_run}")
    print("Итог:", "готов к работе" if ok else "есть проблемы")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
