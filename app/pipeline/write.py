"""Генерация выпуска по разделам с последующей сборкой и проверкой."""
from __future__ import annotations

import logging
from datetime import datetime

from app.deepseek import DeepSeekClient, extract_json
from app.models import Story

log = logging.getLogger(__name__)

PLAN_PROMPT = """Ниже подтверждённые сюжеты дня. Составь план выпуска.
Разделы выбирай только те, где есть значимые события. Не заполняй пустые рубрики.
Ответ строго JSON:
{{"sections": [{{"heading": "...", "story_titles": ["..."], "guidance": "о чём писать в этом разделе"}}]}}

Доступные сюжеты:
{stories}
"""

SECTION_PROMPT = """Напиши раздел выпуска «{heading}».

Что раскрыть: {guidance}

Факты ниже — единственный разрешённый фактический материал. Не добавляй цифры, даты,
цитаты и ссылки, которых здесь нет. Если фактов мало — напиши короче, но честно.

{evidence}

Объём: связный текст, без маркированных списков, без вступительных фраз вроде
«в этом разделе». Не пиши заголовок раздела — он добавится автоматически.
"""

REVIEW_PROMPT = """Ты — выпускающий редактор. Проверь выпуск и верни исправленный текст.

Проверь: нет ли выдуманных чисел и дат; не перепутана ли дата события с датой публикации;
нет ли повторов; не выдан ли слух за факт; нет ли канцелярита и рекламных эпитетов;
сохранена ли структура и абзацы.

Ничего не добавляй от себя. Если всё в порядке — верни текст без изменений.
Верни только текст выпуска, без пояснений.

Выпуск:
{text}
"""


class DigestWriter:
    def __init__(self, client: DeepSeekClient, system_prompt: str, profile: dict) -> None:
        self.client = client
        self.system_prompt = system_prompt
        self.profile = profile
        self.usage = {"input": 0, "output": 0}

    def _chat(self, prompt: str, *, thinking: bool = True, json_mode: bool = False, temperature: float = 0.5):
        result = self.client.chat(
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
            thinking=thinking,
            reasoning_effort="high",
            json_mode=json_mode,
            temperature=temperature,
        )
        self.usage["input"] += result.input_tokens
        self.usage["output"] += result.output_tokens
        return result

    # ------------------------------------------------------------------ plan
    def plan(self, stories: list[Story]) -> list[dict]:
        payload = [
            {
                "title": s.title,
                "category": s.category,
                "summary": s.summary,
                "sources": s.domains,
                "facts": [c.statement for c in s.claims[:6]],
            }
            for s in stories
        ]
        prompt = PLAN_PROMPT.format(stories=_json(payload))
        if len(prompt) > 60000:
            prompt = prompt[:60000]
        result = self._chat(prompt, thinking=False, json_mode=True, temperature=0.2)
        try:
            data = extract_json(result.text)
            sections = data.get("sections") or []
        except Exception as exc:  # noqa: BLE001
            log.warning("План не получен, делаю один раздел: %s", exc)
            sections = []
        if not sections:
            sections = [{"heading": "", "story_titles": [s.title for s in stories], "guidance": "Раскрыть все сюжеты"}]
        return sections

    # --------------------------------------------------------------- writing
    def write(self, stories: list[Story], day: datetime, date_label: str) -> tuple[str, dict]:
        by_title = {s.title: s for s in stories}
        sections = self.plan(stories)
        rendered: list[str] = []
        for section in sections:
            picked = [by_title[t] for t in section.get("story_titles", []) if t in by_title]
            if not picked:
                picked = [s for s in stories if s.category == section.get("category")]
            if not picked:
                continue
            evidence = _evidence_block(picked)
            prompt = SECTION_PROMPT.format(
                heading=section.get("heading") or "Главное",
                guidance=section.get("guidance") or "Объясни события, контекст и последствия",
                evidence=evidence,
            )
            result = self._chat(prompt, thinking=True, temperature=0.6)
            body = result.text.strip()
            if not body:
                log.warning("Пустой раздел «%s» — пропускаю", section.get("heading"))
                continue
            heading = (section.get("heading") or "").strip()
            rendered.append(f"{heading}\n\n{body}" if heading else body)

        if not rendered:
            return "", self.usage

        title_line = f"Новости за {date_label} — {self.profile.get('agent_name', 'DAILY INTELLIGENCE KZ')}"
        intro = self._picture_of_day(stories)
        text = title_line + "\n\n" + (intro + "\n\n" if intro else "") + "\n\n".join(rendered)
        return text, self.usage

    def _picture_of_day(self, stories: list[Story]) -> str:
        if not stories:
            return ""
        listing = "\n".join(f"- {s.title}: {s.summary[:200]}" for s in stories[:10])
        prompt = (
            "Напиши 3–5 предложений «картины дня»: что главное изменилось сегодня и почему это "
            "важно читателю из Казахстана. Без вступлений и обращений. Только связный текст.\n\n"
            f"{listing}"
        )
        result = self._chat(prompt, thinking=False, temperature=0.4)
        return result.text.strip()

    # ----------------------------------------------------------------- review
    def review(self, text: str) -> str:
        if not text.strip():
            return text
        # Режем на блоки, чтобы проверка не упиралась в лимит вывода
        chunks = _split_blocks(text, 12000)
        fixed: list[str] = []
        for chunk in chunks:
            result = self._chat(REVIEW_PROMPT.format(text=chunk), thinking=True, temperature=0.2)
            body = result.text.strip()
            fixed.append(body or chunk)
        return "\n\n".join(fixed)


def _evidence_block(stories: list[Story]) -> str:
    blocks = []
    for story in stories:
        lines = [f"Сюжет: {story.title}"]
        if story.summary:
            lines.append(f"Кратко: {story.summary}")
        for claim in story.claims[:10]:
            lines.append(f"- Факт: {claim.statement} (источник: {claim.url})")
        if not story.claims:
            for art in story.articles[:3]:
                lines.append(f"- Материал: {art.title} — {art.snippet[:300]} ({art.url})")
        lines.append("Ссылки: " + ", ".join(story.urls[:3]))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _split_blocks(text: str, limit: int) -> list[str]:
    if len(text) <= limit:
        return [text]
    parts, current = [], ""
    for block in text.split("\n\n"):
        if len(current) + len(block) + 2 > limit and current:
            parts.append(current)
            current = block
        else:
            current = f"{current}\n\n{block}" if current else block
    if current:
        parts.append(current)
    return parts


def _json(value) -> str:
    import json
    return json.dumps(value, ensure_ascii=False, indent=1)
