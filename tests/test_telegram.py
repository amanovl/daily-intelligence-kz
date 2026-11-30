import httpx
import pytest

from app.delivery.telegram import TelegramClient
from app.errors import DeliveryError


def _tg(handler) -> TelegramClient:
    client = TelegramClient("123:ABC", "42")
    client._client = httpx.Client(transport=httpx.MockTransport(handler))
    return client


def test_send_message_ok():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 501}})

    tg = _tg(handler)
    assert tg.send_message("текст") == "501"
    assert len(calls) == 1


def test_telegram_400_does_not_retry():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(400, json={"ok": False, "description": "chat not found"})

    tg = _tg(handler)
    with pytest.raises(DeliveryError) as info:
        tg.send_message("текст")
    assert "chat not found" in str(info.value)
    assert len(calls) == 1


def test_unauthorized_token():
    def handler(request):
        return httpx.Response(401, json={"ok": False, "description": "Unauthorized"})

    tg = _tg(handler)
    with pytest.raises(DeliveryError):
        tg.get_me()


def test_skip_already_delivered_parts(tmp_path):
    from pathlib import Path

    from app.store import Store

    store = Store(Path(tmp_path) / "intel.db")
    store.save_digest("2026-11-30", "built", ["a", "b", "c"], "m", 0, 0)
    digest_id = store._digest_id("2026-11-30")
    store.mark_part_sent(digest_id, 1, "1")

    sent = []

    def handler(request):
        payload = __import__("json").loads(request.content)
        sent.append(payload["text"])
        return httpx.Response(200, json={"ok": True, "result": {"message_id": len(sent)}})

    tg = _tg(handler)
    delivered = tg.send_chunks(["a", "b", "c"], store=store, digest_id=digest_id, day="2026-11-30")
    assert delivered == 2
    assert sent == ["b", "c"]
    store.close()
