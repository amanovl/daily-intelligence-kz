"""Проверка восстановления недоставленного выпуска."""
from pathlib import Path

from app.config import Settings
from app.orchestrator import Orchestrator
from app.store import Store


def test_resume_sends_saved_parts_without_regenerating(tmp_path, monkeypatch):
    day = None
    settings = Settings.load(env={"STATE_DIR": str(tmp_path), "DRY_RUN": "false",
                                  "TELEGRAM_BOT_TOKEN": "1:x", "TELEGRAM_CHAT_ID": "42"})
    orch = Orchestrator(settings)
    day = orch.today().isoformat()

    store = Store(Path(tmp_path) / "intel.db")
    store.save_digest(day, "built", ["часть A", "часть B"], "m", 0, 0)
    store.close()

    sent = []
    orch.deliver = lambda result: sent.extend(result.parts) or len(result.parts)

    def boom(*args, **kwargs):
        raise AssertionError("build_digest не должен вызываться")

    monkeypatch.setattr(orch, "build_digest", boom)
    result = orch.run_once()

    assert sent == ["часть A", "часть B"]
    assert result.parts == ["часть A", "часть B"]
    orch.close()


def test_force_ignores_saved_parts(tmp_path, monkeypatch):
    settings = Settings.load(env={"STATE_DIR": str(tmp_path), "DRY_RUN": "true"})
    orch = Orchestrator(settings)
    day = orch.today().isoformat()

    store = Store(Path(tmp_path) / "intel.db")
    store.save_digest(day, "built", ["старое"], "m", 0, 0)
    store.close()

    called = {"built": False}

    def fake_build(force=False):
        called["built"] = True
        from app.orchestrator import DigestResult
        return DigestResult(day=day, parts=["новое"])

    monkeypatch.setattr(orch, "build_digest", fake_build)
    result = orch.run_once(force=True)
    assert called["built"] is True
    assert result.parts == ["новое"]
    orch.close()
