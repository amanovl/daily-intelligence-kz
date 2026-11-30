"""Конфигурация из переменных окружения. Секреты читаются только здесь."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from app.errors import ConfigError

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"


def _lookup(env: dict[str, str] | None, name: str) -> str | None:
    source = env if env is not None else os.environ
    value = source.get(name)
    if value is None or str(value).strip() == "":
        return None
    return str(value).strip()


def _get(env: dict[str, str] | None, name: str, default: str) -> str:
    value = _lookup(env, name)
    return default if value is None else value


def _get_bool(env: dict[str, str] | None, name: str, default: bool) -> bool:
    value = _lookup(env, name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _get_int(env: dict[str, str] | None, name: str, default: int) -> int:
    value = _lookup(env, name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ConfigError(f"{name} должен быть целым числом, получено: {value!r}") from exc


def _get_float(env: dict[str, str] | None, name: str, default: float) -> float:
    value = _lookup(env, name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ConfigError(f"{name} должен быть числом, получено: {value!r}") from exc


@dataclass(frozen=True)
class Settings:
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api-cdn.deploy.com/api/v1"
    deepseek_model: str = "deepseek-ai/deepseek-v4.1-flash-1017"
    deepseek_fallback_model: str = "zai-org/glm-5.3-flash"
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    telegram_allowed_user_id: str = ""
    timezone: str = "Asia/Almaty"
    daily_send_time: str = "11:30"
    dry_run: bool = True
    log_level: str = "INFO"
    state_dir: Path = ROOT / "state"
    config_dir: Path = CONFIG_DIR
    digest_lookback_hours: int = 26
    min_relevance: float = 1.5
    max_llm_wait_seconds: int = 900

    @classmethod
    def load(cls, env: dict[str, str] | None = None) -> "Settings":
        """Загружает настройки. env подменяет os.environ (для тестов)."""
        return cls(
            deepseek_api_key=_get(env, "DEEPSEEK_API_KEY", ""),
            deepseek_base_url=_get(env, "DEEPSEEK_BASE_URL", "https://api-cdn.deploy.com/api/v1"),
            deepseek_model=_get(env, "DEEPSEEK_MODEL", "deepseek-ai/deepseek-v4.1-flash-1017"),
            deepseek_fallback_model=_get(env, "DEEPSEEK_FALLBACK_MODEL", "zai-org/glm-5.3-flash"),
            telegram_bot_token=_get(env, "TELEGRAM_BOT_TOKEN", ""),
            telegram_chat_id=_get(env, "TELEGRAM_CHAT_ID", ""),
            telegram_allowed_user_id=_get(env, "TELEGRAM_ALLOWED_USER_ID", ""),
            timezone=_get(env, "TIMEZONE", "Asia/Almaty"),
            daily_send_time=_get(env, "DAILY_SEND_TIME", "11:30"),
            dry_run=_get_bool(env, "DRY_RUN", True),
            log_level=_get(env, "LOG_LEVEL", "INFO").upper(),
            state_dir=Path(_get(env, "STATE_DIR", str(ROOT / "state"))),
            config_dir=Path(_get(env, "CONFIG_DIR", str(CONFIG_DIR))),
            digest_lookback_hours=_get_int(env, "DIGEST_LOOKBACK_HOURS", 26),
            min_relevance=_get_float(env, "MIN_RELEVANCE", 1.5),
            max_llm_wait_seconds=_get_int(env, "MAX_LLM_WAIT_SECONDS", 900),
        )

    def require_llm(self) -> None:
        if not self.deepseek_api_key:
            raise ConfigError("Не задан DEEPSEEK_API_KEY — выпуск сгенерировать нельзя")

    def require_telegram(self) -> None:
        if not self.telegram_bot_token or not self.telegram_chat_id:
            raise ConfigError("Не заданы TELEGRAM_BOT_TOKEN и TELEGRAM_CHAT_ID")
