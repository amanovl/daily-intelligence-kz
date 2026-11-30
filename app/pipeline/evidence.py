"""Сбор сюжетов и доказательств: чтение страниц и извлечение фактов."""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

from app.deepseek import DeepSeekClient, extract_json
from app.models import Article, Story

log = logging.getLogger(__name__)

MAX_VERIFY = 12
MAX_FETCH_TEXT = 9000

STORY_PROMPT = """Ты — редактор новостного агентства. Ниже список новостей, отобранных за последние сутки.
Сгруппируй их в самостоятельные сюжеты. Правила:
- один сюжет = одно событие; перепечатки одной новости — один сюжет;
- не объединяй разные события в один сюжет только из-за общей темы;
- для каждого сюжета выбери самые надёжные ссылки (первоисточник в приоритете);
- укажи категорию из списка: kazakhstan_world_economy, ai_models_and_industry,
  ai_automation_engineer, ai_video_and_editing, high_signal_examples;
- не более 12 сюжетов; убери слабые и дублирующиеся.
Ответ строго JSON: {"stories": [{"title": "...", "category": "...", "summary": "...",
"article_indexes": [0, 3], "importance": 0.0}]}
importance — от 0 до 1, насколько это важно для читателя из Казахстана.

Новости:
{articles}
"""

FACT_PROMPT = """Ты — фактчекер. На основе текста страницы извлеки только проверяемые факты
(числа, даты, решения, участники, суммы), которые подтверждаются текстом.
Запрещено добавлять то, чего нет в тексте.

Дай JSON: {{"facts": [{{"statement": "...", "note": "..."}}], "event_date": "YYYY-MM-DD или null"}}

Страница: {url}
Заголовок: {title}
Текст:
{text}
"""


class EvidenceCollector:
    def __init__(self, client: DeepSeekClient, store=None) -> None:
        self.client = client
        self.store = store

    def build_stories(self, articles: list[Article], known_titles: list[str] | None = None) -> list[Story]:
        listing = []
        for idx, art in enumerate(articles[:40]):
            listing.append({
                "index": idx,
                "title": art.title,
                "url": art.url,
                "site": art.site_name or art.domain,
                "published": art.published_at.isoformat() if art.published_at else None,
                "summary": art.snippet[:400],
            })
        history = ""
        if known_titles:
            history = "\nУже освещалось ранее (не повторяй без нового развития):\n- " + \
                "\n- ".join(known_titles[:40])

        prompt = STORY_PROMPT.replace("{articles}", _json(listing) + history)
        result = self.client.chat(
            [{"role": "user", "content": prompt}],
            thinking=True,
            reasoning_effort="high",
            json_mode=True,
            temperature=0.2,
        )
        data = extract_json(result.text)
        stories: list[Story] = []
        for raw in data.get("stories", [])[:12]:
            indexes = [i for i in raw.get("article_indexes", []) if isinstance(i, int) and 0 <= i < len(articles)]
            if not indexes:
                continue
            picked = [articles[i] for i in indexes]
            stories.append(Story(
                title=str(raw.get("title") or picked[0].title)[:300],
                category=str(raw.get("category") or picked[0].category or "general"),
                summary=str(raw.get("summary") or ""),
                articles=picked,
                score=float(raw.get("importance") or 0.0),
            ))
        log.info("Модель сгруппировала новости в %s сюжетов", len(stories))
        return stories[:MAX_VERIFY * 2]

    def verify(self, stories: list[Story], max_stories: int = 8, per_story: int = 2) -> list[Story]:
        def one(story: Story) -> Story:
            for art in story.articles[:per_story]:
                page = self.client.fetch(art.url)
                if not page:
                    continue
                art.content = page["content"][:MAX_FETCH_TEXT]
                art.fetched = True
                facts = self._extract_facts(art, page["title"] or art.title)
                story.claims.extend(facts)
            return story

        with ThreadPoolExecutor(max_workers=3) as pool:
            stories = list(pool.map(one, stories[:max_stories])) + stories[max_stories:]
        return stories

    def _extract_facts(self, art: Article, title: str):
        from app.models import Claim
        prompt = FACT_PROMPT.format(url=art.url, title=title, text=art.content)
        try:
            result = self.client.chat(
                [{"role": "user", "content": prompt}],
                thinking=False,
                json_mode=True,
                temperature=0.0,
            )
            data = extract_json(result.text)
        except Exception as exc:  # noqa: BLE001
            log.warning("Не удалось извлечь факты из %s: %s", art.url, exc)
            return []
        claims = []
        for fact in data.get("facts", [])[:8]:
            statement = str(fact.get("statement") or "").strip()
            if statement:
                claims.append(Claim(statement=statement, url=art.url, note=str(fact.get("note") or "")))
        return claims


def _json(value) -> str:
    import json
    return json.dumps(value, ensure_ascii=False, indent=1)
