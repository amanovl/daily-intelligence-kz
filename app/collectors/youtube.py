"""Поиск и расшифровка YouTube-видео через yt-dlp.

Без API-ключа: поиск через ytsearch, субтитры через авто-дорожки.
Нужны внешние бинарники yt-dlp и ffmpeg (в GitHub Actions ставятся шагом workflow).
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from app.models import normalize_url

log = logging.getLogger(__name__)

SEARCH_TIMEOUT = 180
SUBS_TIMEOUT = 240
MAX_VIDEO_SECONDS = 2 * 3600  # длиннее двух часов — почти всегда стрим, пропускаем


@dataclass
class Video:
    video_id: str
    title: str
    channel: str
    duration: int
    url: str
    published_at: datetime | None = None
    transcript: list[tuple[int, str]] | None = None
    transcript_source: str = ""  # "subtitles" | "asr" | ""

    @property
    def url_key(self) -> str:
        return normalize_url(self.url)

    @property
    def published_day(self) -> str | None:
        return self.published_at.date().isoformat() if self.published_at else None


def yt_dlp_command() -> list[str] | None:
    """Команда запуска yt-dlp.

    Приоритет у модуля в текущем окружении: пакетный exe в PATH может быть
    устаревшим и давать 403 при скачивании аудио.
    """
    try:
        import yt_dlp  # noqa: F401

        return [sys.executable, "-m", "yt_dlp"]
    except ImportError:
        pass
    exe = shutil.which("yt-dlp")
    return [exe] if exe else None


def yt_dlp_path() -> str | None:
    """Совместимость: путь к исполняемому yt-dlp, если он есть."""
    return shutil.which("yt-dlp")


def available() -> bool:
    return yt_dlp_command() is not None


def _run(args: list[str], timeout: int) -> subprocess.CompletedProcess | None:
    cmd = yt_dlp_command()
    if not cmd:
        log.warning("yt-dlp не найден — поиск видео пропущен")
        return None
    try:
        return subprocess.run(
            [*cmd, *args],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        log.warning("yt-dlp: таймаут %s c", timeout)
        return None
    except OSError as exc:
        log.warning("yt-dlp не запустился: %s", exc)
        return None


def search_videos(queries: list[str], per_query: int = 8, max_days: int = 3) -> list[Video]:
    """Ищет видео по запросам, оставляет опубликованные не раньше max_days."""
    found: dict[str, Video] = {}
    cutoff = datetime.now(timezone.utc).timestamp() - max_days * 86400

    for query in queries:
        result = _run(
            ["--flat-playlist", "--dump-single-json", "--no-warnings",
             f"ytsearch{per_query}:{query}"],
            SEARCH_TIMEOUT,
        )
        if not result or result.returncode != 0 or not result.stdout.strip():
            continue
        try:
            data = json.loads(result.stdout)
        except json.JSONDecodeError:
            continue
        for entry in data.get("entries") or []:
            video_id = entry.get("id")
            if not video_id or video_id in found:
                continue
            duration = int(entry.get("duration") or 0)
            if duration and duration > MAX_VIDEO_SECONDS:
                continue
            timestamp = entry.get("timestamp") or entry.get("release_timestamp")
            if timestamp and timestamp < cutoff:
                continue
            found[video_id] = Video(
                video_id=video_id,
                title=(entry.get("title") or "").strip(),
                channel=(entry.get("channel") or entry.get("uploader") or "").strip(),
                duration=duration,
                url=f"https://www.youtube.com/watch?v={video_id}",
                published_at=datetime.fromtimestamp(timestamp, tz=timezone.utc) if timestamp else None,
            )
    log.info("YouTube: найдено %s видео по %s запросам", len(found), len(queries))
    return list(found.values())


def enrich_metadata(video: Video) -> Video:
    """Дополняет дату, длительность, канал и НАСТОЯЩИЙ заголовок видео.

    flat-playlist отдаёт английский локализованный заголовок, а полный запрос —
    русский. Названия расходятся у большинства видео, поэтому фильтр языка
    по заголовку из ленты работал бы неправильно: русский выпуск 24kz выглядел
    как английский и выбрасывался.
    """
    result = _run(
        ["--skip-download", "--no-warnings", "--print",
         "%(upload_date)s|%(duration)s|%(channel)s|%(release_timestamp)s|%(timestamp)s|%(title)s",
         video.url],
        SEARCH_TIMEOUT,
    )
    if not result or result.returncode != 0:
        return video
    # Заголовок может содержать «|», поэтому режем максимум 6 частей
    parts = (result.stdout or "").strip().split("|", 5)
    if len(parts) < 3:
        return video
    raw_date, raw_duration, channel = parts[0], parts[1], parts[2]
    raw_release = parts[3] if len(parts) > 3 else ""
    raw_ts = parts[4] if len(parts) > 4 else ""
    raw_title = parts[5].strip() if len(parts) > 5 else ""

    if raw_title and raw_title != "NA":
        video.title = raw_title

    # Точное время публикации важнее даты: выпуски 24kz выходят каждые
    # два часа, и по одной дате нельзя понять, утренний это выпуск или вечерний.
    for raw in (raw_release, raw_ts):
        stamp = (raw or "").strip()
        if stamp.isdigit() and int(stamp) > 0:
            try:
                video.published_at = datetime.fromtimestamp(int(stamp), tz=timezone.utc)
                break
            except (ValueError, OSError):
                continue
    else:
        if re.fullmatch(r"\d{8}", raw_date or ""):
            try:
                video.published_at = datetime.strptime(raw_date, "%Y%m%d").replace(tzinfo=timezone.utc)
            except ValueError:
                pass

    if raw_duration.isdigit():
        video.duration = int(raw_duration)
    if channel and channel != "NA":
        video.channel = channel
    return video


def list_channel_videos(channel_id: str, limit: int = 12) -> list[Video]:
    """Свежие видео канала (без API-ключа)."""
    result = _run(
        ["--flat-playlist", "--dump-single-json", "--playlist-end", str(limit),
         "--no-warnings", f"https://www.youtube.com/channel/{channel_id}/videos"],
        SEARCH_TIMEOUT,
    )
    if not result or result.returncode != 0 or not result.stdout.strip():
        return []
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        return []
    videos: list[Video] = []
    for entry in data.get("entries") or []:
        video_id = entry.get("id")
        if not video_id:
            continue
        videos.append(Video(
            video_id=video_id,
            title=(entry.get("title") or "").strip(),
            channel=(entry.get("channel") or data.get("channel") or "").strip(),
            duration=int(entry.get("duration") or 0),
            url=f"https://www.youtube.com/watch?v={video_id}",
        ))
    return videos


def collect_channel_videos(channel_ids: list[str], limit: int = 12) -> list[Video]:
    """Собирает свежие видео со всех отслеживаемых каналов."""
    from concurrent.futures import ThreadPoolExecutor

    found: dict[str, Video] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for batch in pool.map(lambda cid: list_channel_videos(cid, limit), channel_ids):
            for video in batch:
                found.setdefault(video.video_id, video)
    log.info("YouTube: собрано %s видео с %s каналов", len(found), len(channel_ids))
    return list(found.values())


def is_news_broadcast(title: str) -> bool:
    """Похоже ли видео на ежедневный новостной выпуск."""
    text = title.lower()
    markers = (
        "новост", "жаңалық", "news", "басты", "top news", "main news",
        "итоги", "обзор", "выпуск", "broadcast", "edition", "сводка",
    )
    return any(marker in text for marker in markers)


# Казахские буквы, которых нет в русском алфавите
KAZAKH_ONLY_LETTERS = "әғқңөұүһі"


def title_language(title: str) -> str:
    """Язык по заголовку: ru, kk, en.

    Дешёвая проверка до расшифровки: казахский выпуск 24kz не нужно
    расшифровывать 12 минут, чтобы потом выбросить.
    """
    text = (title or "").lower()
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "unknown"
    cyrillic = sum(1 for c in letters if "\u0400" <= c <= "\u04FF")
    if cyrillic == 0:
        return "en"
    kazakh = sum(1 for c in letters if c in KAZAKH_ONLY_LETTERS)
    if kazakh and kazakh / len(letters) > 0.03:
        return "kk"
    # «Басты» — казахское «главные»; в русском заголовке его не бывает
    kazakh_words = ("жыл", "жаңа", "топтамасы", "күні", "айы", "басты", "шығарылым",
                    "күндізгі", "таңғы", "кешкі")
    if any(word in text for word in kazakh_words):
        return "kk"
    return "ru"


def enrich_all(videos: list[Video], max_workers: int = 4) -> list[Video]:
    """Параллельно уточняет даты и длительности: поиск их не отдаёт."""
    from concurrent.futures import ThreadPoolExecutor

    if not videos:
        return []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        enriched = list(pool.map(enrich_metadata, videos))
    dated = [v for v in enriched if v.published_at is not None]
    log.info("YouTube: даты получены у %s из %s видео", len(dated), len(enriched))
    return enriched


def filter_fresh(videos: list[Video], max_days: int) -> list[Video]:
    """Оставляет видео не старше max_days. Видео без даты не отбрасывает."""
    from datetime import timedelta

    cutoff = datetime.now(timezone.utc) - timedelta(days=max_days)
    fresh = [v for v in videos if v.published_at is None or v.published_at >= cutoff]
    log.info("YouTube: свежих видео %s из %s", len(fresh), len(videos))
    return fresh


def fetch_transcript(video: Video, langs: str = "ru.*,en.*") -> list[tuple[int, str]]:
    """Скачивает авто-субтитры и возвращает [(мс, текст)]."""
    if not yt_dlp_path():
        return []
    with tempfile.TemporaryDirectory(prefix="dikz_yt_") as tmp:
        out = str(Path(tmp) / "%(id)s.%(ext)s")
        result = _run(
            ["--skip-download", "--write-auto-subs", "--write-subs",
             "--sub-langs", langs, "--sub-format", "json3",
             "--no-warnings", "-o", out, video.url],
            SUBS_TIMEOUT,
        )
        files = sorted(Path(tmp).glob("*.json3"))
        if not files:
            log.info("YouTube: у %s нет субтитров (%s)", video.video_id,
                     (result.stderr or "")[-120:] if result else "yt-dlp недоступен")
            return []
        # Предпочитаем русский
        files.sort(key=lambda p: (".ru" not in p.name, len(p.name)))
        segments = _parse_json3(files[0])
        video.transcript = segments
        video.transcript_source = "subtitles"
        return segments


def fetch_transcript_with_asr(video: Video, use_asr: bool = True) -> list[tuple[int, str]]:
    """Субтитры, а если их нет — собственная расшифровка через faster-whisper.

    У части каналов (24kz) субтитры отключены полностью, поэтому без ASR
    их выпуски недоступны. ASR включается только как резерв: он дорог по CPU.
    """
    segments = fetch_transcript(video)
    if segments:
        return segments
    if not use_asr:
        return []
    from app.collectors import asr

    if not asr.available():
        log.info("YouTube: субтитров нет, ASR недоступен")
        return []
    log.info("YouTube: субтитров нет у %s — включаю ASR", video.video_id)
    result = asr.transcribe_url(video.url, duration_hint=video.duration)
    if result is None:
        return []
    video.transcript = result.segments
    video.transcript_source = "asr"
    return result.segments


def _parse_json3(path: Path) -> list[tuple[int, str]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return []
    segments: list[tuple[int, str]] = []
    for event in data.get("events") or []:
        segs = event.get("segs") or []
        text = "".join(s.get("utf8", "") for s in segs).replace("\n", " ").strip()
        if not text:
            continue
        start = int(event.get("tStartMs") or 0)
        if segments and abs(start - segments[-1][0]) < 1000:
            segments[-1] = (segments[-1][0], f"{segments[-1][1]} {text}".strip())
        else:
            segments.append((start, text))
    cleaned = [(t, re.sub(r"\s+", " ", s)) for t, s in segments]
    return [s for s in cleaned if s[1]]


def format_timestamp(ms: int) -> str:
    total = max(0, ms // 1000)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def transcript_to_text(segments: list[tuple[int, str]], max_chars: int = 48000) -> str:
    """Склеивает расшифровку в текст с разметкой времени каждые ~40 секунд."""
    lines: list[str] = []
    last_mark = -100_000
    for ms, text in segments:
        if ms - last_mark >= 40_000:
            lines.append(f"\n[{format_timestamp(ms)}] {text}")
            last_mark = ms
        else:
            lines.append(f" {text}")
        if sum(len(line) for line in lines) > max_chars:
            lines.append("\n[расшифровка обрезана по лимиту]")
            break
    return "".join(lines).strip()
