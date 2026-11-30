"""Обработчик Telegram-команд через long polling (aiogram не нужен).

Без сервера: `.github/workflows/bot.yml` запускает цикл на ~5 часов,
команды выполняются в том же процессе. Состояние — в SQLite.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx

from app.config import Settings
from app.store import Store

log = logging.getLogger(__name__)

API = "https://api.telegram.org"

HELP_TEXT = """DAILY INTELLIGENCE KZ — персональный новостной агент.

/start — проверка подключения
/today — собрать и прислать выпуск сейчас
/status — состояние, модель, следующее время
/pause — остановить автопубликацию
/resume — возобновить автопубликацию
/time HH:MM — изменить время выпуска
/help — эта справка

Бот не может писать первым: сначала нужно один раз нажать /start."""


class Bot:
    def __init__(self, settings: Settings, store: Store) -> None:
        self.settings = settings
        self.store = store
        self.tz = ZoneInfo(settings.timezone)
        self._http = httpx.Client(timeout=70.0)

    def close(self) -> None:
        self._http.close()

    # ---------------------------------------------------------------- helpers
    def _call(self, method: str, payload: dict) -> dict:
        response = self._http.post(f"{API}/bot{self.settings.telegram_bot_token}/{method}", json=payload)
        try:
            data = response.json()
        except ValueError:
            return {"ok": False}
        if not data.get("ok"):
            log.warning("%s: %s", method, data.get("description"))
        return data

    def is_allowed(self, user_id: int | str) -> bool:
        allowed = str(self.settings.telegram_allowed_user_id or "").strip()
        if not allowed:
            return True
        return str(user_id) == allowed

    def reply(self, chat_id: str | int, text: str) -> None:
        self._call("sendMessage", {"chat_id": chat_id, "text": text, "disable_web_page_preview": True})

    def authorised_chat_id(self, chat_id: str | int) -> str:
        if not chat_id:
            raise RuntimeError("Нет chat_id — нажмите /start из личного чата")
        if self.settings.telegram_chat_id and str(chat_id) != str(self.settings.telegram_chat_id):
            raise RuntimeError("Этот чат не разрешён")
        return str(chat_id)

    # ------------------------------------------------------------------ poll
    def run(self, max_seconds: int = 4 * 3600) -> None:
        self.settings.require_telegram()
        offset = int(self.store.get_setting("tg_offset", "0") or 0)
        deadline = time.monotonic() + max_seconds
        log.info("Слушаю команды Telegram %s c", max_seconds)
        while time.monotonic() < deadline:
            data = self._call("getUpdates", {"offset": offset, "timeout": 50, "allowed_updates": ["message"]})
            for update in data.get("result") or []:
                offset = int(update["update_id"]) + 1
                self.store.set_setting("tg_offset", str(offset))
                self.handle(update)
            self.store.set_setting("tg_offset", str(offset))

    def handle(self, update: dict) -> None:
        message = update.get("message") or {}
        text = (message.get("text") or "").strip()
        chat = message.get("chat") or {}
        user = message.get("from") or {}
        chat_id = chat.get("id")
        if not text or not chat_id:
            return
        if chat.get("type") != "private":
            return
        if not self.is_allowed(user.get("id", "")):
            log.warning("Отклонена команда от чужого пользователя %s", user.get("id"))
            self.reply(chat_id, "Доступ к этому боту закрыт.")
            return

        command, _, argument = text.partition(" ")
        command = command.split("@")[0].lower()

        if command == "/start":
            self.store.set_setting("chat_id", str(chat_id))
            self.reply(chat_id, f"Подключено. chat_id={chat_id}\n\n" + HELP_TEXT)
        elif command == "/help":
            self.reply(chat_id, HELP_TEXT)
        elif command == "/status":
            self.reply(chat_id, self.status_text())
        elif command == "/pause":
            self.store.set_setting("paused", "1")
            self.reply(chat_id, "Автопубликация приостановлена. /resume возобновит.")
        elif command == "/resume":
            self.store.set_setting("paused", "0")
            self.reply(chat_id, "Автопубликация возобновлена.")
        elif command == "/time":
            revised = (argument or "").strip()
            if _valid_time(revised):
                self.store.set_setting("send_time", revised)
                self.reply(chat_id, f"Время выпуска изменено на {revised} ({self.settings.timezone}).")
            else:
                self.reply(chat_id, "Формат: /time HH:MM, например /time 09:30")
        elif command == "/today":
            self.reply(chat_id, "Собираю выпуск. Это может занять несколько минут.")
            self._send_today(chat_id)
        else:
            self.reply(chat_id, "Неизвестная команда. /help")

    def _send_today(self, chat_id: str | int) -> None:
        from app.orchestrator import Orchestrator

        orch = Orchestrator(self.settings)
        try:
            result = orch.build_digest(force=True)
            for part in result.parts:
                self.reply(chat_id, part)
        except Exception as exc:  # noqa: BLE001
            log.exception("Ошибка сборки выпуска по /today")
            self.reply(chat_id, f"Не удалось собрать выпуск: {exc}")
        finally:
            orch.close()

    def status_text(self) -> str:
        now = datetime.now(self.tz)
        paused = self.store.get_setting("paused") == "1"
        send_time = self.store.get_setting("send_time", self.settings.daily_send_time)
        replied = (
            f"Время: {now:%H:%M} ({self.settings.timezone})\n"
            f"Ежедневный выпуск: {send_time}\n"
            f"Автопубликация: {'на паузе' if paused else 'включена'}\n"
            f"Модель: {self.settings.deepseek_model}\n"
            f"Выпуск сегодня: {self.store.digest_status(now.date().isoformat()) or 'не собран'}"
        )
        return replied


def _valid_time(value: str) -> bool:
    if len(value) != 5 or value[2] != ":":
        return False
    hh, mm = value[:2], value[3:]
    if not (hh.isdigit() and mm.isdigit()):
        return False
    return 0 <= int(hh) <= 23 and 0 <= int(mm) <= 59


def main() -> int:
    """Запуск long-polling цикла: python -m app.bot"""
    import sys

    settings = Settings.load()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    store = Store(settings.state_dir / "intel.db")
    bot = Bot(settings, store)
    try:
        bot.run()
    except KeyboardInterrupt:
        log.info("Остановлен вручную")
    finally:
        bot.close()
        store.close()
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
