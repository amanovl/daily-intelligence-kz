"""Доставка в Telegram. Только текстовые сообщения, без разметки."""
from __future__ import annotations

import logging
import time

import httpx

from app.errors import DeliveryError

log = logging.getLogger(__name__)

API = "https://api.telegram.org"


class TelegramClient:
    def __init__(self, token: str, chat_id: str, timeout: float = 60.0) -> None:
        if not token:
            raise DeliveryError("Не задан TELEGRAM_BOT_TOKEN")
        self.token = token
        self.chat_id = chat_id
        self._client = httpx.Client(timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "TelegramClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def send_message(self, text: str, *, chat_id: str | None = None, retries: int = 3) -> str:
        target = chat_id or self.chat_id
        if not target:
            raise DeliveryError("Не задан TELEGRAM_CHAT_ID")
        payload = {"chat_id": target, "text": text, "disable_web_page_preview": True}
        last_error = ""
        for attempt in range(1, retries + 1):
            try:
                response = self._client.post(f"{API}/bot{self.token}/sendMessage", json=payload)
            except httpx.HTTPError as exc:
                last_error = str(exc)
                time.sleep(min(2 ** attempt, 15))
                continue
            if response.status_code == 200:
                data = response.json()
                if data.get("ok"):
                    return str((data.get("result") or {}).get("message_id", ""))
                last_error = str(data.get("description", "Telegram ответил ok=false"))
            elif response.status_code == 400:
                raise DeliveryError(f"Telegram отверг сообщение: {_description(response)}")
            elif response.status_code == 429:
                retry_after = _retry_after(response)
                log.warning("Telegram 429, жду %s c", retry_after)
                time.sleep(retry_after)
                continue
            else:
                last_error = f"HTTP {response.status_code}: {_description(response)}"
            time.sleep(min(2 ** attempt, 15))
        raise DeliveryError(f"Не удалось отправить сообщение: {last_error}")

    def send_chunks(
        self,
        parts: list[str],
        store=None,
        digest_id: int | None = None,
        day: str | None = None,
    ) -> int:
        """Отправляет части по порядку, продолжая с недоставленных."""
        if store is not None and digest_id is not None and day is not None:
            pending = {row["part_no"] for row in store.pending_parts(day)}
        else:
            pending = set(range(1, len(parts) + 1))

        delivered = 0
        for idx, part in enumerate(parts, start=1):
            if idx not in pending:
                log.info("Часть %s уже доставлена — пропускаю", idx)
                continue
            message_id = self.send_message(part)
            delivered += 1
            if store is not None and digest_id is not None:
                store.mark_part_sent(digest_id, idx, message_id)
        return delivered

    def get_me(self) -> dict:
        response = self._client.get(f"{API}/bot{self.token}/getMe")
        if response.status_code != 200:
            raise DeliveryError(f"Неверный токен бота: HTTP {response.status_code}")
        return response.json().get("result") or {}


def _description(response: httpx.Response) -> str:
    try:
        return str(response.json().get("description", ""))
    except ValueError:
        return response.text[:200]


def _retry_after(response: httpx.Response) -> int:
    try:
        return int(response.json().get("parameters", {}).get("retry_after", 5))
    except (ValueError, TypeError):
        return 5
