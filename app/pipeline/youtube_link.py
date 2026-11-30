"""Сопоставление сюжетов сводки с YouTube-видео и нарезка их на главы."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from app.collectors.youtube import Video, format_timestamp, transcript_to_text
from app.deepseek import DeepSeekClient, extract_json
from app.models import Story

log = logging.getLogger(__name__)

MAX_VIDEOS = 6
MAX_STYLES = 4

MATCH_PROMPT = """Ты — редактор, который собирает видео к новостной сводке.

Ниже сюжеты сводки и список найденных YouTube-видео. Определи, какие видео
действительно рассказывают о тех же событиях.

Правила:
- видео должно реально освещать событие, а не просто совпадать по теме;
- одно видео может покрывать несколько сюжетов — это нормально и полезно;
- если видео не относится к сюжетам, не включай его;
- приоритет видео, где в одном ролике покрыто больше сюжетов сводки;
- не выдумывай видео и их id.

Ответ строго JSON:
{{"matches": [{{"video_id": "...", "story_titles": ["..."], "reason": "коротко почему"}}]}}

Сюжеты:
{stories}

Видео:
{videos}
"""

SEGMENT_PROMPT = """Ты — редактор новостного выпуска. Ниже расшифровка видео с таймкодами.
Разбей выпуск на сюжеты — как в новостной программе.

Правила:
- каждый сюжет — отдельная тема: событие, решение, происшествие, репортаж;
- начало и конец — по таймкодам расшифровки, не выдумывай время;
- не делай глав длиннее 10 минут: длинные блоки дроби по подтемам;
- пропускай рекламу, погоду, анонсы и проходные фразы ведущего;
- заголовок — коротко и по сути, до 70 символов;
- summary — одна-две фразы: что именно произошло и почему это важно;
- порядок — по времени в видео;
- если в выпуске меньше трёх реальных сюжетов, верни только их.

Ответ строго JSON:
{{"chapters": [{{"title": "...", "start": "M:SS", "end": "M:SS", "summary": "..."}}]}}

Видео: {title} ({channel})
Длительность: {duration}

Расшифровка:
{transcript}
"""

CHAPTERS_PROMPT = """Ты — монтажёр-редактор. Ниже расшифровка YouTube-видео с таймкодами
и список сюжетов новостной сводки. Найди в расшифровке, где именно говорится о каждом сюжете.

Правила:
- указывай только те сюжеты, которые действительно обсуждаются в видео;
- начало и конец — по таймкодам расшифровки, не выдумывай время;
- если сюжет упомянут вскользь, всё равно укажи его, но с точным отрезком;
- отрезки не должны пересекаться без причины;
- порядок — по времени в видео.

Ответ строго JSON:
{{"chapters": [{{"story_title": "...", "start": "M:SS", "end": "M:SS", "what": "одна фраза, о чём речь"}}]}}

Видео: {title} ({url})
Длительность: {duration}

Расшифровка:
{transcript}

Сюжеты сводки:
{stories}
"""

MIN_OVERLAP_WORDS = 2


def segment_broadcast(client: DeepSeekClient, video: Video) -> list[dict]:
    """Разбивает новостной выпуск на сюжеты по таймкодам.

    Это главный режим: видео первично, текст сводки строится из этих сюжетов.
    Модель видит расшифровку с отметками времени и возвращает главы.
    """
    if not video.transcript:
        return []
    transcript = transcript_to_text(video.transcript, max_chars=120_000)
    prompt = SEGMENT_PROMPT.format(
        title=video.title,
        channel=video.channel or "неизвестен",
        duration=format_timestamp(video.duration * 1000),
        transcript=transcript,
    )
    try:
        result = client.chat(
            [{"role": "user", "content": prompt}],
            thinking=True, json_mode=True, temperature=0.1,
        )
        data = extract_json(result.text)
    except Exception as exc:  # noqa: BLE001
        log.warning("Разметка выпуска %s не удалась: %s", video.video_id, exc)
        return []

    total = video.duration or 0
    chapters: list[dict] = []
    for raw in data.get("chapters", []):
        start = _to_seconds(raw.get("start"))
        end = _to_seconds(raw.get("end"))
        title = str(raw.get("title") or "").strip()
        if start is None or end is None or not title or end <= start:
            continue
        if total and start >= total:
            continue
        end = min(end, total) if total else end
        chapters.append({
            "title": title,
            "start": start,
            "end": end,
            "start_label": format_timestamp(start * 1000),
            "end_label": format_timestamp(end * 1000),
            "summary": str(raw.get("summary") or "").strip(),
            "link": f"{video.url}&t={start}s",
        })
    chapters.sort(key=lambda c: c["start"])
    log.info("YouTube: %s размечен на %s сюжетов", video.video_id, len(chapters))
    return chapters


def render_broadcast(matches: list[VideoMatch]) -> str:
    """Основной блок выпуска: видео и что в нём с какой минуты."""
    blocks: list[str] = []
    for idx, match in enumerate(matches, start=1):
        video = match.video
        head = [f"{idx}. {video.title}"]
        meta = [x for x in (video.channel, format_timestamp(video.duration * 1000) if video.duration else "",
                            f"опубликовано {video.published_day}" if video.published_day else "") if x]
        if meta:
            head.append(" · ".join(meta))
        head.append(video.url)
        for ch in match.chapters:
            head.append("")
            head.append(f"{ch['start_label']}–{ch['end_label']} — {ch['title']}")
            if ch.get("summary"):
                head.append(f"   {ch['summary']}")
            head.append(f"   {ch['link']}")
        blocks.append("\n".join(head))
    return "\n\n".join(blocks)


def video_queries(stories: list[Story], profile: dict, day_label: str = "") -> list[str]:
    """Поисковые запросы под ежедневные новостные обзоры.

    Заголовки конкретных новостей плохо ищутся на YouTube (криминальные сводки,
    спортивные результаты видео не имеют). Поэтому опираемся на обзорные форматы
    и темы профиля — так выше шанс найти ролик, где за день собраны все новости.
    """
    queries: list[str] = []
    if day_label:
        queries.append(f"новости Казахстана {day_label}")
        queries.append(f"обзор новостей за {day_label} Казахстан")
    queries.append("новости Казахстана сегодня главное")
    queries.append("новости Казахстана за день обзор")
    for cat in (profile.get("topic_priorities") or [])[:2]:
        topics = [t for t in (cat.get("topics") or []) if isinstance(t, str)]
        if topics:
            queries.append(f"{topics[0]} Казахстан новости")
    # Темы сюжетов — только как уточнение, не основой списка
    for story in stories[:2]:
        title = story.title.strip()
        if title and len(title) > 15:
            queries.append(title[:100])
    seen, unique = set(), []
    for query in queries:
        key = query.lower()
        if key not in seen:
            seen.add(key)
            unique.append(query[:120])
    return unique[:6]


CIRYLLIC_MIN_RATIO = 0.55
TRANSCRIPT_MIN_CHARS = 400
TOPIC_MIN_SCORE = 0.25

# Казахские буквы, которых нет в русском алфавите. Их заметная доля
# означает казахский текст: такой выпуск не годится для русской сводки.
KAZAKH_ONLY = "әғқңөұүһі"
KAZAKH_MAX_RATIO = 0.03


def profile_keywords(profile: dict) -> list[str]:
    """Ключевые слова профиля для проверки тематики видео."""
    keywords: list[str] = []
    for cat in profile.get("topic_priorities") or []:
        for topic in cat.get("topics") or []:
            if isinstance(topic, str) and len(topic) > 3:
                keywords.append(topic.lower())
    return keywords


def topic_relevance(segments: list[tuple[int, str]], keywords: list[str]) -> float:
    """Доля ключевых слов профиля, встретившихся в расшифровке."""
    if not keywords:
        return 1.0
    text = " ".join(s for _, s in segments).lower()
    if not text:
        return 0.0
    hits = sum(1 for kw in keywords if kw.split()[0] in text)
    return hits / len(keywords)


def detect_language(segments: list[tuple[int, str]]) -> str:
    """Определяет язык расшифровки: ru, kk или en."""
    text = " ".join(s for _, s in segments)
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "unknown"
    cyrillic = sum(1 for c in letters if "\u0400" <= c <= "\u04FF")
    if cyrillic / len(letters) < CIRYLLIC_MIN_RATIO:
        return "en"
    kazakh = sum(1 for c in letters if c.lower() in KAZAKH_ONLY)
    if kazakh / len(letters) > KAZAKH_MAX_RATIO:
        return "kk"
    return "ru"


def transcript_usable(segments: list[tuple[int, str]]) -> tuple[bool, str]:
    """Отсеивает мусорные авто-субтитры (шум распознавания, чужой язык).

    Возвращает (годится, причина).
    """
    if not segments:
        return False, "нет субтитров"
    text = " ".join(s for _, s in segments)
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False, "нет текста"
    cyrillic = sum(1 for c in letters if "\u0400" <= c <= "\u04FF")
    ratio = cyrillic / len(letters)
    if ratio < CIRYLLIC_MIN_RATIO:
        return False, f"не русский текст (кириллица {ratio:.0%})"
    kazakh = sum(1 for c in letters if c.lower() in KAZAKH_ONLY)
    if kazakh / len(letters) > KAZAKH_MAX_RATIO:
        return False, "казахский выпуск — сводка только на русском"
    words = [w for w in text.split() if len(w) > 2]
    if len(text) < TRANSCRIPT_MIN_CHARS or len(words) < 80:
        return False, f"слишком короткая расшифровка ({len(text)} символов)"
    avg_len = sum(len(w) for w in words) / max(1, len(words))
    if avg_len < 3.0:
        return False, "похоже на шум распознавания"
    music = text.count("[музыка]") + text.count("[Music]")
    if music > len(segments) * 0.4:
        return False, "слишком много музыкальных вставок"
    return True, "ok"


@dataclass
class VideoMatch:
    video: Video
    story_titles: list[str] = field(default_factory=list)
    chapters: list[dict] = field(default_factory=list)
    reason: str = ""

    @property
    def covered_count(self) -> int:
        return len(self.chapters) or len(self.story_titles)


def match_videos(
    client: DeepSeekClient,
    stories: list[Story],
    videos: list[Video],
) -> list[VideoMatch]:
    """Просит модель сопоставить видео с сюжетами, затем проверяет ответ."""
    if not stories or not videos:
        return []
    story_payload = [{"title": s.title, "summary": s.summary[:200]} for s in stories]
    video_payload = [
        {"video_id": v.video_id, "title": v.title, "channel": v.channel,
         "duration": v.duration, "published": v.published_day}
        for v in videos
    ]
    prompt = MATCH_PROMPT.format(stories=_json(story_payload), videos=_json(video_payload))
    try:
        result = client.chat(
            [{"role": "user", "content": prompt}],
            thinking=False, json_mode=True, temperature=0.1,
        )
        data = extract_json(result.text)
    except Exception as exc:  # noqa: BLE001
        log.warning("Сопоставление видео не удалось: %s", exc)
        return []

    by_id = {v.video_id: v for v in videos}
    known_titles = {s.title for s in stories}
    matches: list[VideoMatch] = []
    for raw in data.get("matches", [])[:MAX_VIDEOS]:
        video = by_id.get(str(raw.get("video_id")))
        if not video:
            continue
        titles = [t for t in (raw.get("story_titles") or []) if t in known_titles]
        if not titles:
            continue
        matches.append(VideoMatch(video=video, story_titles=titles,
                                  reason=str(raw.get("reason") or "")))

    # Видео, покрывающее больше сюжетов, идёт первым
    matches.sort(key=lambda m: len(m.story_titles), reverse=True)
    log.info("YouTube: модель отобрала %s видео", len(matches))
    return matches[:MAX_VIDEOS]


def build_chapters(
    client: DeepSeekClient,
    match: VideoMatch,
    stories: list[Story],
) -> VideoMatch:
    """Определяет по расшифровке, о каких сюжетах и с какого по какое время."""
    if not match.video.transcript:
        return match
    transcript = transcript_to_text(match.video.transcript)
    wanted = [s for s in stories if s.title in match.story_titles] or stories[:5]
    payload = [{"title": s.title, "summary": s.summary[:150]} for s in wanted]
    prompt = CHAPTERS_PROMPT.format(
        title=match.video.title,
        url=match.video.url,
        duration=format_timestamp(match.video.duration * 1000),
        transcript=transcript,
        stories=_json(payload),
    )
    if len(prompt) > 150_000:
        log.info("Расшифровка %s слишком длинная — главы не строю", match.video.video_id)
        return match
    try:
        result = client.chat(
            [{"role": "user", "content": prompt}],
            thinking=True, json_mode=True, temperature=0.1,
        )
        data = extract_json(result.text)
    except Exception as exc:  # noqa: BLE001
        log.warning("Главы для %s не построены: %s", match.video.video_id, exc)
        return match
    total = match.video.duration or 0
    chapters = []
    for raw in data.get("chapters", []):
        start = _to_seconds(raw.get("start"))
        end = _to_seconds(raw.get("end"))
        title = str(raw.get("story_title") or "").strip()
        if start is None or end is None or not title:
            continue
        if end <= start:
            continue
        if total and start >= total:
            continue
        chapters.append({
            "story_title": title,
            "start": start,
            "end": min(end, total) if total else end,
            "start_label": format_timestamp(start * 1000),
            "end_label": format_timestamp((min(end, total) if total else end) * 1000),
            "what": str(raw.get("what") or "").strip(),
            "link": f"{match.video.url}&t={start}s",
        })
    chapters.sort(key=lambda c: c["start"])
    match.chapters = chapters
    return match


def _to_seconds(value) -> int | None:
    if isinstance(value, (int, float)):
        return max(0, int(value))
    text = str(value or "").strip()
    if not text:
        return None
    parts = text.split(":")
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return None
    if len(nums) == 3:
        return nums[0] * 3600 + nums[1] * 60 + nums[2]
    if len(nums) == 2:
        return nums[0] * 60 + nums[1]
    if len(nums) == 1:
        return nums[0]
    return None


def render_videos(matches: list[VideoMatch]) -> str:
    """Блок «Видео по этой сводке» для Telegram."""
    usable = [m for m in matches if m.chapters or m.story_titles]
    if not usable:
        return ""
    blocks = ["ВИДЕО ПО ЭТОЙ СВОДКЕ"]
    for idx, match in enumerate(usable, start=1):
        video = match.video
        header = f"{idx}. {video.title}"
        meta = []
        if video.channel:
            meta.append(video.channel)
        if video.duration:
            meta.append(format_timestamp(video.duration * 1000))
        if video.published_day:
            meta.append(f"опубликовано {video.published_day}")
        lines = [header]
        if meta:
            lines.append(" · ".join(meta))
        lines.append(video.url)
        if match.chapters:
            lines.append("")
            for chapter in match.chapters:
                lines.append(
                    f"{chapter['start_label']}–{chapter['end_label']} — {chapter['story_title']}"
                )
                if chapter.get("what"):
                    lines.append(f"   {chapter['what']}")
                lines.append(f"   {chapter['link']}")
        elif match.story_titles:
            lines.append("Затрагивает: " + ", ".join(match.story_titles))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, indent=1)
