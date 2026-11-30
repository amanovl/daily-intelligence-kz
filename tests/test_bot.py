from pathlib import Path

import pytest

from app.bot import Bot, _valid_time
from app.config import Settings
from app.store import Store


def _bot(tmp_path, **env):
    base = {"TELEGRAM_BOT_TOKEN": "1:x", "TELEGRAM_CHAT_ID": "42", "STATE_DIR": str(tmp_path)}
    base.update(env)
    settings = Settings.load(env=base)
    store = Store(Path(tmp_path) / "intel.db")
    bot = Bot(settings, store)
    bot.reply = lambda chat_id, text: _sent.append((chat_id, text))
    return bot, store


_sent: list[tuple] = []


def _update(text, chat_id=42, user_id=42, chat_type="private"):
    return {"update_id": 1, "message": {"text": text, "chat": {"id": chat_id, "type": chat_type},
                                        "from": {"id": user_id}}}


def test_valid_time():
    assert _valid_time("09:30") is True
    assert _valid_time("23:59") is True
    assert _valid_time("24:00") is False
    assert _valid_time("9:30") is False
    assert _valid_time("абв") is False


def test_start_registers_chat(tmp_path):
    _sent.clear()
    bot, store = _bot(tmp_path)
    bot.handle(_update("/start"))
    assert _sent and "chat_id=42" in _sent[0][1]
    assert store.get_setting("chat_id") == "42"
    store.close()


def test_foreign_user_rejected(tmp_path):
    _sent.clear()
    bot, store = _bot(tmp_path, TELEGRAM_ALLOWED_USER_ID="42")
    bot.handle(_update("/status", user_id=99))
    assert "закрыт" in _sent[0][1]
    store.close()


def test_pause_resume(tmp_path):
    _sent.clear()
    bot, store = _bot(tmp_path)
    bot.handle(_update("/pause"))
    assert store.get_setting("paused") == "1"
    bot.handle(_update("/resume"))
    assert store.get_setting("paused") == "0"
    store.close()


def test_time_change_valid_and_invalid(tmp_path):
    _sent.clear()
    bot, store = _bot(tmp_path)
    bot.handle(_update("/time 08:45"))
    assert store.get_setting("send_time") == "08:45"
    bot.handle(_update("/time 25:00"))
    assert "Формат" in _sent[-1][1]
    store.close()


def test_group_chat_ignored(tmp_path):
    _sent.clear()
    bot, store = _bot(tmp_path)
    bot.handle(_update("/start", chat_type="group"))
    assert _sent == []
    store.close()


def test_unknown_command(tmp_path):
    _sent.clear()
    bot, store = _bot(tmp_path)
    bot.handle(_update("/weather"))
    assert "Неизвестная" in _sent[0][1]
    store.close()
