"""Минимальный клиент DeepSeek: Chat Completions, Search API, Fetch API.

Официальная документация: https://api-docs.deepseek.com
Без внешних SDK — только httpx, чтобы поведение было предсказуемым.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

from app.errors import LLMAuthError, LLMError, LLMQuotaError, SearchError

log = logging.getLogger(__name__)

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


@dataclass
class ChatResult:
    text: str
    thinking: str
    model: str
    input_tokens: int
    output_tokens: int
    searches: int
    fetches: int

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class DeepSeekClient:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-flash",
        fallback_model: str = "deepseek-v4-pro",
        timeout: float = 300.0,
        max_retries: int = 4,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise LLMAuthError("Не задан DEEPSEEK_API_KEY")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.fallback_model = fallback_model
        self.timeout = timeout
        self.max_retries = max_retries
        self._client = client or httpx.Client(timeout=httpx.Timeout(timeout, connect=30.0))
        self._owned = client is None
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        # Узнаём один раз, есть ли у провайдера Search/Fetch API.
        self.search_available = True
        self.fetch_available = True

    def close(self) -> None:
        if self._owned:
            self._client.close()

    def __enter__(self) -> "DeepSeekClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ utils
    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any],
        no_retry: frozenset[int] = frozenset(),
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            started = time.monotonic()
            try:
                response = self._client.request(method, url, headers=self._headers(), json=payload)
            except httpx.TimeoutException as exc:
                last_error = exc
                self._backoff(attempt, f"таймаут {method} {path}")
                continue
            except httpx.HTTPError as exc:
                last_error = exc
                self._backoff(attempt, f"сетевая ошибка {method} {path}: {exc}")
                continue

            elapsed = time.monotonic() - started
            status = response.status_code
            if status == 200:
                log.debug("%s %s ok за %.1f c", method, path, elapsed)
                return response.json()

            if status == 401:
                raise LLMAuthError("DeepSeek отклонил ключ (401). Проверь DEEPSEEK_API_KEY")
            if status == 402:
                raise LLMQuotaError("На балансе DeepSeek недостаточно средств (402)")
            if status == 403:
                raise LLMError(self._error_message(response, "Доступ запрещён (403)"))
            if status == 400:
                raise LLMError(self._error_message(response, "Некорректный запрос к DeepSeek (400)"))
            if status in RETRYABLE_STATUS and status not in no_retry:
                last_error = LLMError(f"HTTP {status} на {path}")
                self._backoff(attempt, f"HTTP {status} на {path}")
                continue
            if status in no_retry:
                raise LLMError(f"HTTP {status} на {path} (без повторов)")
            raise LLMError(f"Неожиданный ответ DeepSeek: HTTP {status}")

        raise LLMError(f"DeepSeek недоступен после {self.max_retries} попыток: {last_error}")

    @staticmethod
    def _error_message(response: httpx.Response, fallback: str) -> str:
        try:
            data = response.json()
            return str(data.get("error", {}).get("message") or fallback)
        except (ValueError, AttributeError):
            return fallback

    @staticmethod
    def _backoff(attempt: int, reason: str) -> None:
        delay = min(2 ** attempt, 30)
        log.warning("%s — повтор через %s c", reason, delay)
        time.sleep(delay)

    # -------------------------------------------------------------------- chat
    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        thinking: bool = True,
        reasoning_effort: str = "high",
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        web_tools: bool = False,
    ) -> ChatResult:
        """Один вызов Chat Completions.

        web_tools=True включает серверный поиск и чтение ссылок DeepSeek
        (deepseek_web_search + deepseek_read_url) — они не тарифицируются,
        оплачиваются только токены.
        """
        used_model = model or self.model
        payload: dict[str, Any] = {
            "model": used_model,
            "messages": messages,
            "stream": False,
        }
        if thinking:
            payload["thinking"] = {"type": "enabled"}
            payload["reasoning_effort"] = reasoning_effort
        else:
            payload["thinking"] = {"type": "disabled"}
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if web_tools:
            tools = []
            if not thinking:
                tools.append({"type": "deepseek_web_search", "name": "deepseek_web_search"})
            tools.append({"type": "deepseek_read_url", "name": "deepseek_read_url"})
            payload["tools"] = tools

        data = self._request(
            "POST", "/chat/completions", payload,
            # У части провайдеров (Deploy) json_object + thinking отвечают 500
            no_retry=frozenset({500}) if json_mode and thinking else frozenset(),
        )

        if "error" in data and not data.get("choices"):
            raise LLMError(f"DeepSeek вернул ошибку генерации: {data['error']}")

        choices = data.get("choices") or []
        if not choices:
            raise LLMError("DeepSeek вернул пустой ответ без choices")
        message = choices[0].get("message") or {}

        # Провайдер может вернуть пустой content при включённых размышлениях.
        # Тогда повторяем без них: пустой ответ хуже, чем ответ без thinking.
        if json_mode and not (message.get("content") or "").strip():
            log.info("Пустой content в JSON-режиме — повтор без размышлений")
            payload["thinking"] = {"type": "disabled"}
            payload.pop("reasoning_effort", None)
            data = self._request("POST", "/chat/completions", payload)
            choices = data.get("choices") or []
            if not choices:
                raise LLMError("DeepSeek вернул пустой ответ без choices")
            message = choices[0].get("message") or {}

        usage = data.get("usage") or {}
        server_tools = usage.get("server_tool_use") or {}

        input_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        output_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens

        return ChatResult(
            text=(message.get("content") or "").strip(),
            thinking=(message.get("reasoning_content") or "").strip(),
            model=data.get("model") or used_model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            searches=int(server_tools.get("tool_search") or 0),
            fetches=int(server_tools.get("tool_fetch") or 0),
        )

    # ------------------------------------------------------------------ search
    def search(
        self,
        query: str,
        *,
        count: int = 10,
        need_content: bool = False,
    ) -> list[dict[str, Any]]:
        """Search API DeepSeek. Возвращает список результатов."""
        if not self.search_available:
            return []
        payload = {"query": query[:128], "count": max(1, min(count, 50)), "need_content": need_content}
        try:
            data = self._request("POST", "/v1/tools/search", payload)
        except LLMError as exc:
            # У некоторых провайдеров (Deploy) этого эндпоинта нет вовсе.
            # Один раз выясняем это и больше не тратим время на повторы.
            if "400" in str(exc) or "404" in str(exc):
                log.info("Search API недоступен у провайдера — работаю только на RSS")
                self.search_available = False
                return []
            raise SearchError(str(exc)) from exc
        return data.get("results") or []

    # ------------------------------------------------------------------- fetch
    def fetch(self, url: str) -> dict[str, str] | None:
        """Fetch API DeepSeek: URL -> {title, content} в Markdown."""
        if not self.fetch_available:
            return None
        try:
            data = self._request("POST", "/v1/tools/fetch", {"url": url})
        except LLMError as exc:
            if "400" in str(exc) or "404" in str(exc):
                log.info("Fetch API недоступен у провайдера — читаю страницы напрямую")
                self.fetch_available = False
                return self._fetch_direct(url)
            log.warning("Не удалось прочитать %s: %s", url, exc)
            return None
        content = data.get("content") or ""
        if not content.strip():
            return None
        return {"title": data.get("title") or "", "content": content}

    def _fetch_direct(self, url: str) -> dict[str, str] | None:
        """Чтение страницы напрямую, когда у провайдера нет Fetch API.

        Достаём заголовок и текст, выбрасываем скрипты, стили и навигацию.
        """
        try:
            response = self._client.get(
                url,
                timeout=20.0,
                follow_redirects=True,
                headers={"User-Agent": "Mozilla/5.0 (compatible; DailyIntelligenceKZ/1.0)"},
            )
        except httpx.HTTPError as exc:
            log.warning("Не удалось прочитать %s напрямую: %s", url, exc)
            return None
        if response.status_code != 200 or not response.text:
            log.info("Страница %s вернула HTTP %s", url, response.status_code)
            return None
        return _html_to_text(response.text)


def _html_to_text(html: str, max_chars: int = 12000) -> dict[str, str] | None:
    """Вытаскивает заголовок и основной текст из HTML без сторонних библиотек."""
    import re

    if not html or "<" not in html:
        return None

    title = ""
    match = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
    if match:
        title = _unescape(match.group(1)).strip()

    body = html
    for tag in ("script", "style", "noscript", "nav", "footer", "header", "aside", "form"):
        body = re.sub(rf"<{tag}[^>]*>.*?</{tag}>", " ", body, flags=re.IGNORECASE | re.DOTALL)

    # Текст из абзацев — так сохраняется структура и отсекается разметка
    paragraphs = re.findall(r"<p[^>]*>(.*?)</p>", body, flags=re.IGNORECASE | re.DOTALL)
    text = "\n".join(_html_to_plain(p) for p in paragraphs)
    if len(text.strip()) < 200:
        text = _html_to_plain(body)

    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) < 120:
        return None
    return {"title": title, "content": text[:max_chars]}


def _html_to_plain(fragment: str) -> str:
    import re

    text = re.sub(r"<[^>]+>", " ", fragment)
    text = _unescape(text)
    return re.sub(r"[ \t\xa0]+", " ", text).strip()


def _unescape(text: str) -> str:
    import html as html_module

    return html_module.unescape(text)


def extract_json(text: str) -> Any:
    """Достаёт JSON из ответа модели, терпимо к ```json обёрткам."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1] if "\n" in cleaned else cleaned
        cleaned = cleaned.rsplit("```", 1)[0]
        cleaned = cleaned.strip()
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = min((cleaned.find("{") if cleaned.find("{") >= 0 else 10**9),
                    (cleaned.find("[") if cleaned.find("[") >= 0 else 10**9))
        if start == 10**9:
            raise LLMError("В ответе модели нет JSON")
        end = max(cleaned.rfind("}"), cleaned.rfind("]"))
        if end <= start:
            raise LLMError("JSON в ответе модели обрезан")
        return json.loads(cleaned[start : end + 1])
