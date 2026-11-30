"""Сбор кандидатов новостей через Search API и RSS-каналы."""
from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import httpx

from app.deepseek import DeepSeekClient
from app.errors import SearchError
from app.models import Article, parse_datetime

log = logging.getLogger(__name__)

# Поисковые запросы строятся из USER_PROFILE.json, но базовые — зашиты:
# это страховка на случай сбоя профиля.
BASE_QUERIES: list[tuple[str, str]] = [
    ("kazakhstan_world_economy", "Казахстан экономика Национальный банк тенге бюджет инвестиции today"),
    ("kazakhstan_world_economy", "Kazakhstan economy oil trade logistics Central Asia news today"),
    ("ai_models_and_industry", "new AI model release OpenAI Anthropic Google DeepSeek NVIDIA this week"),
    ("ai_automation_engineer", "AI agents MCP agent harness OpenCode Codex n8n automation news this week"),
    ("ai_video_and_editing", "AI video generation ComfyUI ffmpeg Higgsfield fal.ai update this week"),
]

UA = "DailyIntelligenceKZ/0.1 (+https://github.com/amanovl/daily-intelligence-kz)"


def build_queries(profile: dict, lookback_hours: int) -> list[tuple[str, str]]:
    """Строит запросы: по одному-два на каждую приоритетную категорию профиля."""
    queries: list[tuple[str, str]] = []
    categories = profile.get("topic_priorities") or []
    for cat in sorted(categories, key=lambda c: c.get("priority", 99)):
        cat_id = cat.get("id", "general")
        topics = [t for t in (cat.get("topics") or []) if isinstance(t, str)]
        if not topics:
            continue
        head = " OR ".join(topics[:4])
        queries.append((cat_id, f"{head} news"))
        latin = [t for t in topics if re.fullmatch(r"[A-Za-z0-9 .\-]+", t)]
        if latin:
            queries.append((cat_id, f"{' '.join(latin[:3])} release update"))
    # Всегда добавляем казахстанский контур, даже если профиль поменяли
    queries.append(("kazakhstan_world_economy", "Kazakhstan government economy news"))
    queries.append(("kazakhstan_world_economy", "Казахстан новости экономика"))
    seen, unique = set(), []
    for cat_id, q in queries:
        key = q.lower()
        if key not in seen:
            seen.add(key)
            unique.append((cat_id, q))
    return unique or BASE_QUERIES


def _to_datetime(value: str | None) -> datetime | None:
    return parse_datetime(value)


class NewsCollector:
    def __init__(self, client: DeepSeekClient, lookback_hours: int = 26) -> None:
        self.client = client
        self.lookback_hours = lookback_hours

    def collect(self, profile: dict, sources: dict, per_query: int = 10, max_workers: int = 4) -> list[Article]:
        queries = build_queries(profile, self.lookback_hours)
        articles: list[Article] = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                pool.submit(self._search_one, cat_id, query, per_query)
                for cat_id, query in queries
            ]
            for future in futures:
                articles.extend(future.result())

        feeds = [url for url in (sources.get("rss_feeds") or []) if isinstance(url, str)]
        articles.extend(self._collect_feeds(feeds))

        log.info("Собрано %s кандидатов из %s запросов и %s лент", len(articles), len(queries), len(feeds))
        return articles

    def _search_one(self, category: str, query: str, count: int) -> list[Article]:
        try:
            results = self.client.search(query, count=count, need_content=False)
        except SearchError as exc:
            log.warning("Поиск '%s' не удался: %s", query, exc)
            return []
        out: list[Article] = []
        for item in results:
            url = item.get("url")
            title = (item.get("title") or "").strip()
            if not url or not title:
                continue
            published = _to_datetime(item.get("date"))
            if published and self._too_old(published):
                continue
            out.append(Article(
                url=url,
                title=title,
                snippet=(item.get("summary") or item.get("snippet") or "").strip(),
                site_name=(item.get("site_name") or "").strip(),
                published_at=published,
                authority=int(item.get("authority") if item.get("authority") is not None else -1),
                relevance=float(item.get("rerank_score") or 0.0),
                category=category,
                source_kind="search",
            ))
        return out

    def _too_old(self, published: datetime) -> bool:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=self.lookback_hours + 24)
        return published < cutoff

    # ------------------------------------------------------------------ RSS
    def _collect_feeds(self, feeds: list[str]) -> list[Article]:
        if not feeds:
            return []
        articles: list[Article] = []

        def fetch_one(feed_url: str) -> list[Article]:
            try:
                with httpx.Client(timeout=20.0, follow_redirects=True, headers={"User-Agent": UA}) as c:
                    response = c.get(feed_url)
                if response.status_code != 200:
                    log.debug("Лента %s вернула %s", feed_url, response.status_code)
                    return []
                return parse_feed(response.text, feed_url)
            except Exception as exc:  # noqa: BLE001 — лента не должна ронять прогон
                log.warning("Не удалось прочитать ленту %s: %s", feed_url, exc)
                return []

        with ThreadPoolExecutor(max_workers=4) as pool:
            for batch in pool.map(fetch_one, feeds):
                articles.extend(batch)
        return articles


def parse_feed(xml_text: str, feed_url: str) -> list[Article]:
    """Парсит RSS 2.0 и Atom. Возвращает статьи с датой внутри окна."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    items: list[Article] = []
    cutoff = datetime.now(timezone.utc) - timedelta(hours=72)

    def text(node: ET.Element, tag: str) -> str:
        found = node.findtext(tag)
        return (found or "").strip()

    # Atom
    for entry in root.findall(".//{http://www.w3.org/2005/Atom}entry"):
        link = ""
        for el in entry.findall("{http://www.w3.org/2005/Atom}link"):
            if el.get("rel", "alternate") == "alternate" and el.get("href"):
                link = el.get("href")
                break
        title = entry.findtext("{http://www.w3.org/2005/Atom}title") or ""
        published = entry.findtext("{http://www.w3.org/2005/Atom}published") or \
            entry.findtext("{http://www.w3.org/2005/Atom}updated")
        if link and title:
            dt = _to_datetime(published)
            if not dt or dt >= cutoff:
                items.append(Article(url=link, title=title.strip(), snippet="", site_name=feed_url,
                                     published_at=dt, source_kind="rss"))

    # RSS 2.0
    for item in root.findall(".//item"):
        link = text(item, "link")
        title = text(item, "title")
        published = text(item, "pubDate") or text(item, "date")
        dt = None
        if published:
            # RFC 822 из RSS
            try:
                from email.utils import parsedate_to_datetime
                dt = parsedate_to_datetime(published)
            except (TypeError, ValueError):
                dt = _to_datetime(published)
        if link and title:
            if not dt or dt >= cutoff:
                items.append(Article(url=link, title=title.strip(), site_name=feed_url,
                                     published_at=dt, source_kind="rss"))
    return items
