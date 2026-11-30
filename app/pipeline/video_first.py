"""Видео — основа выпуска.

Порядок работы перевёрнут относительно классической сводки: сначала находятся
новостные выпуски за сутки, они размечаются по таймкодам, и уже из этих
размеченных сюжетов собирается короткий текст-навигация.

Смысл: владелец смотрит видео, а не читает. Текст нужен, чтобы понять,
что смотреть и с какой минуты.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from app.collectors.youtube import Video
from app.deepseek import DeepSeekClient
from app.pipeline.youtube_link import VideoMatch, render_broadcast, segment_broadcast

log = logging.getLogger(__name__)

# Сколько выпусков максимум берём в сводку. Каждый русский выпуск 24kz идёт
# без субтитров, поэтому требует расшифровки на слух: ~12 минут на CPU за
# 46-минутный выпуск. Два выпуска — ~25 минут, это укладывается в бюджет
# до полудня. Третий не влезает: выпуск придёт после обеда.
MAX_BROADCASTS = 1
# Минимум сюжетов, чтобы выпуск считался содержательным
MIN_CHAPTERS = 3

MERGE_PROMPT = """Ты — редактор ежедневной видеосводки. Ниже сюжеты из нескольких
новостных выпусков за сутки, каждый с таймкодом.

Задача: собрать один список главных событий дня.

Правила:
- одно событие, показанное в разных выпусках — это ОДНО событие;
- для каждого события укажи, в каком видео и с какой минуты его смотреть;
- порядок — по важности для зрителя из Казахстана, а не по времени эфира;
- важность: влияние на страну, экономику, безопасность, технологии, геополитика;
- отбрось погоду, происшествия без последствий, светские новости, спорт без контекста;
- оставь 7-10 событий, не больше;
- не выдумывай таймкоды и названия видео — бери только из списка.

Ответ строго JSON:
{{"events": [{{"title": "кратко, до 70 символов", "summary": "1-2 фразы, что произошло", "why": "одна фраза, почему это важно", "video_index": 0, "start": "M:SS"}}]}}

Видео (индекс — порядковый номер в этом списке):
{videos}

Сюжеты из выпусков:
{chapters}
"""


CONTEXT_PROMPT = """Ты — редактор, который дополняет видеосводку фактами из прессы.

Ниже список событий, которые показаны в видео, и материалы из RSS-лент.
Добавь к событиям только то, чего нет в видео: цифры, сроки, фамилии,
официальную реакцию, фон.

Правила:
- не пересказывай событие — добавляй новое;
- если про событие в прессе ничего нет — просто пропусти его;
- не выдумывай цифры и цитаты, бери только из материалов;
- одна-две фразы на событие, не больше;
- sources — домены, откуда взял факт.

Ответ строго JSON:
{{"notes": [{{"event": "название события как в списке", "note": "что добавить", "sources": ["домен"]}}]}}

События из видео:
{events}

Материалы прессы:
{stories}
"""


@dataclass
class Event:
    """Событие дня, привязанное к конкретному месту в видео."""

    title: str
    summary: str
    why: str = ""
    video_index: int = 0
    start: int = 0
    start_label: str = ""
    link: str = ""


@dataclass
class VideoDigest:
    """Готовый видеовыпуск."""

    matches: list[VideoMatch] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)

    @property
    def has_content(self) -> bool:
        return bool(self.matches) and any(m.chapters for m in self.matches)


def build_video_digest(
    client: DeepSeekClient,
    candidates: list[Video],
    max_broadcasts: int = MAX_BROADCASTS,
) -> VideoDigest:
    """Расшифровывает выпуски, размечает их и сводит в список событий дня."""
    if not candidates:
        return VideoDigest()

    from app.collectors import youtube
    from app.pipeline.youtube_link import transcript_usable

    matches: list[VideoMatch] = []
    for video in candidates:
        if len(matches) >= max_broadcasts:
            break
        # Без годной расшифровки размечать нечего
        segments = youtube.fetch_transcript_with_asr(video)
        ok, reason = transcript_usable(segments)
        if not ok:
            log.info("Видео %s отброшено: %s", video.video_id, reason)
            continue
        log.info("Видео %s: расшифровка из %s, %s фрагментов",
                 video.video_id, video.transcript_source or "неизвестно", len(segments))

        chapters = segment_broadcast(client, video)
        if len(chapters) < MIN_CHAPTERS:
            log.info("Видео %s отброшено: сюжетов %s < %s",
                     video.video_id, len(chapters), MIN_CHAPTERS)
            continue
        matches.append(VideoMatch(
            video=video,
            story_titles=[c["title"] for c in chapters],
            chapters=chapters,
        ))

    if not matches:
        return VideoDigest()

    # Больше всего сюжетов — обычно самый полный выпуск дня, он идёт первым
    matches.sort(key=lambda m: len(m.chapters), reverse=True)

    events = merge_events(client, matches)
    return VideoDigest(matches=matches, events=events)


def merge_events(client: DeepSeekClient, matches: list[VideoMatch]) -> list[Event]:
    """Сводит сюжеты из разных выпусков в один рейтинг событий дня."""
    videos_payload = [
        {"index": i, "title": m.video.title, "channel": m.video.channel,
         "published": m.video.published_day}
        for i, m in enumerate(matches)
    ]
    chapters_payload = []
    for i, match in enumerate(matches):
        for ch in match.chapters:
            chapters_payload.append({
                "video_index": i,
                "title": ch["title"],
                "start": ch["start_label"],
                "summary": ch.get("summary", ""),
            })

    prompt = MERGE_PROMPT.format(
        videos=json.dumps(videos_payload, ensure_ascii=False, indent=1),
        chapters=json.dumps(chapters_payload, ensure_ascii=False, indent=1),
    )
    try:
        result = client.chat(
            [{"role": "user", "content": prompt}],
            thinking=True, json_mode=True, temperature=0.2,
        )
        from app.deepseek import extract_json

        data = extract_json(result.text)
    except Exception as exc:  # noqa: BLE001
        log.warning("Сведение событий не удалось (%s) — беру сюжеты первого выпуска", exc)
        return _fallback_events(matches)

    events: list[Event] = []
    for raw in data.get("events", []):
        title = str(raw.get("title") or "").strip()
        if not title:
            continue
        idx = int(raw.get("video_index") or 0)
        if not 0 <= idx < len(matches):
            idx = 0
        start_seconds = _label_to_seconds(raw.get("start"))
        match = matches[idx]
        event = Event(
            title=title,
            summary=str(raw.get("summary") or "").strip(),
            why=str(raw.get("why") or "").strip(),
            video_index=idx,
            start=start_seconds,
            start_label=_seconds_to_label(start_seconds),
            link=f"{match.video.url}&t={start_seconds}s",
        )
        events.append(event)

    if not events:
        return _fallback_events(matches)
    log.info("Видеосводка: событий %s из %s выпусков", len(events), len(matches))
    return events


def _fallback_events(matches: list[VideoMatch]) -> list[Event]:
    """Резерв: если модель не свела события, берём главы ведущего выпуска."""
    main = matches[0]
    events = []
    for ch in main.chapters[:10]:
        events.append(Event(
            title=ch["title"],
            summary=ch.get("summary", ""),
            video_index=0,
            start=ch["start"],
            start_label=ch["start_label"],
            link=ch["link"],
        ))
    return events


def render_video_digest(digest: VideoDigest) -> str:
    """Текст выпуска: список событий со ссылками, затем полная разметка видео."""
    if not digest.has_content:
        return ""

    blocks: list[str] = []

    if digest.events:
        lines = ["ГЛАВНОЕ ЗА ДЕНЬ — СМОТРЕТЬ В ВИДЕО"]
        for i, event in enumerate(digest.events, start=1):
            lines.append("")
            lines.append(f"{i}. {event.title}")
            if event.summary:
                lines.append(f"   {event.summary}")
            if event.why:
                lines.append(f"   Почему важно: {event.why}")
            if event.link:
                lines.append(f"   ▶ с {event.start_label}: {event.link}")
        blocks.append("\n".join(lines))

    if digest.matches:
        blocks.append("ПОЛНАЯ РАЗМЕТКА ВЫПУСКОВ\n\n" + render_broadcast(digest.matches))

    return "\n\n".join(blocks)


def _label_to_seconds(value) -> int:
    text = str(value or "").strip()
    if not text:
        return 0
    parts = text.split(":")
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return 0
    if len(nums) == 3:
        return nums[0] * 3600 + nums[1] * 60 + nums[2]
    if len(nums) == 2:
        return nums[0] * 60 + nums[1]
    return nums[0] if nums else 0


def _seconds_to_label(seconds: int) -> str:
    total = max(0, seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
