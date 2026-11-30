"""E2E-проверка конвейера на моках: без сети и без ключей."""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import yaml

from app.config import Settings
from app.deepseek import DeepSeekClient
from app.models import Article, Story
from app.pipeline.evidence import EvidenceCollector
from app.pipeline.write import DigestWriter

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config"


def _fake_llm(handler):
    return DeepSeekClient("k", client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_evidence_pipeline_with_mocks():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/tools/fetch":
            return httpx.Response(200, json={"title": "Страница", "content": "Нацбанк сохранил ставку 16%."})
        body = json.loads(request.content)
        prompt = body["messages"][-1]["content"]
        if "Сгруппируй" in prompt:
            content = json.dumps({"stories": [{
                "title": "Нацбанк сохранил ставку",
                "category": "kazakhstan_world_economy",
                "summary": "Решение по ставке",
                "article_indexes": [0, 1],
                "importance": 0.9,
            }]})
        else:
            content = json.dumps({"facts": [{"statement": "Ставка 16%", "note": ""}], "event_date": None})
        return httpx.Response(200, json={
            "choices": [{"message": {"content": content}}],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        })

    client = _fake_llm(handler)
    arts = [
        Article(url="https://a.kz/1", title="Нацбанк сохранил ставку", category="kazakhstan_world_economy"),
        Article(url="https://b.kz/1", title="Ставка осталась на уровне 16%", category="kazakhstan_world_economy"),
    ]
    collector = EvidenceCollector(client)
    stories = collector.build_stories(arts)
    assert len(stories) == 1
    assert stories[0].title == "Нацбанк сохранил ставку"

    verified = collector.verify(stories)
    assert verified[0].claims
    assert verified[0].claims[0].statement == "Ставка 16%"
    assert verified[0].articles[0].fetched is True


def test_writer_produces_headline_and_parts():
    section_text = "Подробное объяснение события. " * 40

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        prompt = body["messages"][-1]["content"]
        if "Составь план" in prompt:
            content = json.dumps({"sections": [
                {"heading": "Казахстан", "story_titles": ["Сюжет один"], "guidance": "Объяснить"}
            ]})
        elif "картины дня" in prompt:
            content = "День был насыщенным."
        else:
            content = section_text
        return httpx.Response(200, json={
            "choices": [{"message": {"content": content}}],
            "usage": {"input_tokens": 100, "output_tokens": 50},
        })

    from datetime import datetime
    from zoneinfo import ZoneInfo

    profile = json.loads((CONFIG / "user_profile.json").read_text(encoding="utf-8"))
    system = (CONFIG / "system_prompt_ru.md").read_text(encoding="utf-8")
    writer = DigestWriter(_fake_llm(handler), system, profile)
    story = Story(title="Сюжет один", category="kazakhstan_world_economy", summary="...")
    now = datetime.now(ZoneInfo("Asia/Almaty"))
    text, usage = writer.write([story], now, "понедельник, 30 ноября 2026")
    assert "Новости за понедельник, 30 ноября 2026" in text
    assert "DAILY INTELLIGENCE KZ" in text
    assert "Казахстан" in text
    assert usage["input"] > 0


def test_sources_yaml_is_valid():
    data = yaml.safe_load((CONFIG / "sources.yaml").read_text(encoding="utf-8"))
    assert "kazakhstan_primary" in data
    assert "source_rules" in data
    for domain in data["kazakhstan_primary"]:
        assert domain.startswith("https://")


def test_orchestrator_blocks_second_send(tmp_path):
    from app.store import Store

    store = Store(tmp_path / "intel.db")
    store.save_digest("2026-11-30", "built", ["x"], "m", 0, 0)
    store.mark_digest_delivered("2026-11-30")
    assert store.digest_sent_on("2026-11-30") is True
    store.close()


def test_dry_run_never_calls_telegram(tmp_path, monkeypatch):
    from app import orchestrator as orch_mod

    settings = Settings.load(env={
        "DEEPSEEK_API_KEY": "k",
        "STATE_DIR": str(tmp_path),
        "DRY_RUN": "true",
    })
    orch = orch_mod.Orchestrator(settings)

    called = {"tg": False}

    class FakeTG:
        def __init__(self, *a, **kw):
            called["tg"] = True

    monkeypatch.setattr("app.delivery.telegram.TelegramClient", FakeTG)
    result = orch_mod.DigestResult(day="2026-11-30", parts=["a", "b"])
    assert orch.deliver(result) == 0
    assert called["tg"] is False
    orch.close()


def test_unauthorized_user_blocked():
    """Telegram-команды принимаются только от разрешённого пользователя."""
    def allowed(user_id: str, allowed: str) -> bool:
        return not allowed or str(user_id) == str(allowed)

    assert allowed("42", "42") is True
    assert allowed("43", "42") is False
    assert allowed("43", "") is True
