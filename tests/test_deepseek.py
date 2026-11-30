import json

import httpx
import pytest

from app.deepseek import DeepSeekClient, extract_json
from app.errors import LLMAuthError, LLMError


def _client(handler, **kwargs) -> DeepSeekClient:
    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport, timeout=5.0)
    return DeepSeekClient("test-key", client=http, max_retries=1, **kwargs)


def test_chat_success():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-key"
        body = json.loads(request.content)
        assert body["model"] == "deepseek-flash"
        return httpx.Response(200, json={
            "model": "deepseek-flash",
            "choices": [{"message": {"content": " Привет ", "reasoning_content": "думал"}}],
            "usage": {"input_tokens": 12, "output_tokens": 7,
                      "server_tool_use": {"tool_search": 1, "tool_fetch": 2}},
        })

    client = _client(handler)
    result = client.chat([{"role": "user", "content": "hi"}])
    assert result.text == "Привет"
    assert result.thinking == "думал"
    assert result.total_tokens == 19
    assert result.searches == 1
    assert client.total_input_tokens == 12


def test_auth_error_raises():
    def handler(request):
        return httpx.Response(401, json={"error": {"message": "bad key"}})

    client = _client(handler)
    with pytest.raises(LLMAuthError):
        client.chat([{"role": "user", "content": "hi"}])


def test_quota_error_raises():
    from app.errors import LLMQuotaError

    def handler(request):
        return httpx.Response(402, json={"error": {"message": "no balance"}})

    client = _client(handler)
    with pytest.raises(LLMQuotaError):
        client.chat([{"role": "user", "content": "hi"}])


def test_bad_request_raises_with_message():
    def handler(request):
        return httpx.Response(400, json={"error": {"message": "invalid model"}})

    client = _client(handler)
    with pytest.raises(LLMError) as info:
        client.chat([{"role": "user", "content": "hi"}])
    assert "invalid model" in str(info.value)


def test_empty_choices_raises():
    def handler(request):
        return httpx.Response(200, json={"choices": []})

    client = _client(handler)
    with pytest.raises(LLMError):
        client.chat([{"role": "user", "content": "hi"}])


def test_search_returns_results():
    def handler(request):
        assert request.url.path == "/v1/tools/search"
        return httpx.Response(200, json={"results": [{"title": "t", "url": "https://a.kz"}]})

    client = _client(handler)
    assert client.search("q")[0]["url"] == "https://a.kz"


def test_fetch_returns_none_on_empty():
    def handler(request):
        return httpx.Response(200, json={"title": "", "content": ""})

    client = _client(handler)
    assert client.fetch("https://a.kz") is None


def test_web_tools_declared_when_thinking_off():
    captured = {}

    def handler(request):
        captured.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    client = _client(handler)
    client.chat([{"role": "user", "content": "hi"}], thinking=False, web_tools=True)
    names = [t["name"] for t in captured["tools"]]
    assert "deepseek_read_url" in names
    assert "deepseek_web_search" in names
    assert captured["thinking"] == {"type": "disabled"}


def test_thinking_off_omits_web_search_only_when_not_requested():
    captured = {}

    def handler(request):
        captured.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    client = _client(handler)
    client.chat([{"role": "user", "content": "hi"}], thinking=False)
    assert "tools" not in captured


def test_extract_json_plain():
    assert extract_json('{"a": 1}') == {"a": 1}


def test_extract_json_fenced():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_extract_json_with_preamble():
    assert extract_json('Вот ответ: {"a": 1} — готово') == {"a": 1}


def test_extract_json_array():
    assert extract_json("[1, 2, 3]") == [1, 2, 3]
