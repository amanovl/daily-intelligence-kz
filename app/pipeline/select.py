"""Отбор и дедупликация кандидатов без LLM."""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher

from app.models import Article, normalize_url

STOP = set("""
и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только
или это мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже
ни быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей может они
тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под
будет ж тогда кто этот того потому этого какой совсем ним здесь этом один почти мой тем
чтобы нее сейчас были куда зачем всех никогда можно при наконец два об другой хоть после
над больше тот через эти нас про всего них какая много разве три эту моя впрочем хорошо
свою этой перед иногда лучше чуть том нельзя такой им более всегда конечно всю между
the and for with from that this news update release today week new
""".split())

DEFAULT_PRIMARY_DOMAINS = {
    "akorda.kz", "gov.kz", "nationalbank.kz", "stat.gov.kz", "astanahub.com",
    "digital.gov.kz", "aifc.kz",
}


def title_tokens(title: str) -> set[str]:
    words = re.findall(r"[a-zа-яё0-9]{4,}", title.lower())
    return {w for w in words if w not in STOP}


def is_duplicate(a_title: str, b_title: str, threshold: float = 0.72) -> bool:
    ta, tb = title_tokens(a_title), title_tokens(b_title)
    if not ta or not tb:
        return False
    if len(ta & tb) / len(ta | tb) >= 0.55:
        return True
    return SequenceMatcher(None, " ".join(sorted(ta)), " ".join(sorted(tb))).ratio() >= threshold


def dedupe(articles: list[Article]) -> list[Article]:
    """Убирает повторы URL и смысловые дубли, оставляя самый свежий материал."""
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    ordered = sorted(
        articles,
        key=lambda a: a.published_at is None,  # сначала материалы с датой
    )
    by_url: dict[str, Article] = {}
    for art in ordered:
        by_url.setdefault(normalize_url(art.url), art)

    result: list[Article] = []
    for art in by_url.values():
        if any(is_duplicate(art.title, kept.title) for kept in result):
            continue
        result.append(art)
    _ = epoch
    return result


def relevance_score(art: Article, primary_domains: set[str]) -> float:
    value = art.relevance
    if art.authority >= 3:
        value += 1.0
    if art.domain in primary_domains:
        value += 0.8
    if art.published_at:
        age_hours = (datetime.now(timezone.utc) - art.published_at) / timedelta(hours=1)
        if age_hours <= 26:
            value += 0.6
        elif age_hours <= 72:
            value += 0.2
    return value


def rank(articles: list[Article], min_relevance: float, sources: dict) -> list[Article]:
    """Порядок: свежесть + авторство источника + релевантность."""
    primary_domains = DEFAULT_PRIMARY_DOMAINS | {
        str(d).strip().lower() for d in (sources.get("primary_domains") or []) if d
    }
    strong = [a for a in articles if a.relevance >= min_relevance or a.domain in primary_domains]
    if len(strong) >= 15:
        articles = strong
    return sorted(articles, key=lambda a: relevance_score(a, primary_domains), reverse=True)
