import json
from pathlib import Path

import pytest

from app.config import Settings


def test_defaults_are_safe():
    settings = Settings.load(env={})
    assert settings.dry_run is True
    assert settings.timezone == "Asia/Almaty"
    assert settings.daily_send_time == "11:40"
    assert settings.deepseek_model == "deepseek-ai/deepseek-v4.1-flash-1017"
    assert settings.deepseek_fallback_model == "zai-org/glm-5.3-flash"
    assert settings.deepseek_api_key == ""


def test_bool_parsing():
    assert Settings.load(env={"DRY_RUN": "false"}).dry_run is False
    assert Settings.load(env={"DRY_RUN": "yes"}).dry_run is True
    assert Settings.load(env={"DRY_RUN": "0"}).dry_run is False


def test_missing_key_raises():
    from app.errors import ConfigError
    settings = Settings.load(env={})
    with pytest.raises(ConfigError):
        settings.require_llm()


def test_telegram_requires_both():
    from app.errors import ConfigError
    settings = Settings.load(env={"TELEGRAM_BOT_TOKEN": "x"})
    with pytest.raises(ConfigError):
        settings.require_telegram()


def test_bad_int_raises():
    from app.errors import ConfigError
    with pytest.raises(ConfigError):
        Settings.load(env={"DIGEST_LOOKBACK_HOURS": "abc"})


def test_profile_json_is_valid():
    path = Path(__file__).resolve().parent.parent / "config" / "user_profile.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["delivery"]["max_telegram_message_chars"] == 4096
    assert data["timezone"] == "Asia/Almaty"
    assert len(data["topic_priorities"]) >= 4
