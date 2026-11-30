"""Простые модели данных без внешних зависимостей."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from urllib.parse import urlparse

URL_TRACKING_PREFIXES = ("utm_", "fbclid", "gclid", "yclid", "mc_cid", "mc_eid", "ref", "source")


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Article:
    url: str
    title: str
    snippet: str = ""
    site_name: str = ""
    published_at: datetime | None = None
    event_at: datetime | None = None
    category: str = ""
    relevance: float = 0.0
    authority: int = -1
    content: str = ""
    fetched: bool = False
    source_kind: str = "search"
    id: int | None = None

    @property
    def domain(self) -> str:
        try:
            host = urlparse(self.url).netloc.lower()
        except ValueError:
            return ""
        return host[4:] if host.startswith("www.") else host

    @property
    def url_key(self) -> str:
        return normalize_url(self.url)


@dataclass
class Claim:
    """Факт, подтверждённый чтением страницы."""
    statement: str
    url: str
    note: str = ""


@dataclass
class Story:
    title: str
    category: str
    summary: str
    articles: list[Article] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    score: float = 0.0
    id: int | None = None

    @property
    def urls(self) -> list[str]:
        seen: list[str] = []
        for a in self.articles:
            if a.url not in seen:
                seen.append(a.url)
        return seen

    @property
    def domains(self) -> list[str]:
        seen: list[str] = []
        for a in self.articles:
            if a.domain and a.domain not in seen:
                seen.append(a.domain)
        return seen

    @property
    def independent_source_count(self) -> int:
        return len(self.domains)


def normalize_url(url: str) -> str:
    """Нормализованный ключ URL без трекинговых параметров и якорей."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return url.strip()
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = parsed.path.rstrip("/")
    if path.lower().endswith((".html", ".htm", ".php")):
        path = re.sub(r"\.(html|htm|php)$", "", path, flags=re.I)
    return f"{netloc}{path}".lower()


def strip_tracking_query(url: str) -> str:
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return url
    if not parsed.query:
        return url
    kept = []
    for part in parsed.query.split("&"):
        key = part.split("=", 1)[0].lower()
        if any(key.startswith(p) or key == p for p in URL_TRACKING_PREFIXES):
            continue
        kept.append(part)
    query = "&".join(kept)
    return parsed._replace(query=query).geturl()


def parse_datetime(value: str | None) -> datetime | None:
    """Разбор RFC3339 и ISO-8601 с 'Z'."""
    if not value:
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt
