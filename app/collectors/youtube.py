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

    @property
    def url_key(self) -> str:
        return normalize_url(self.url)

    @property
    def published_day(self) -> str | None:
        return self.published_at.date().isoformat() if self.published_at else None


def yt_dlp_path() -> str | None:
    return shutil.which("yt-dlp")


def available() -> bool:
    return yt_dlp_path() is not None


def _run(args: list[str], timeout: int) -> subprocess.CompletedProcess | None:
    exe = yt_dlp_path()
    if not exe:
        log.warning("yt-dlp не найден — поиск видео пропущен")
        return None
    try:
        return subprocess.run(
            [exe, *args],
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
    """Дополняет дату публикации и длительность точными данными видео."""
    result = _run(
        ["--skip-download", "--no-warnings", "--print",
         "%(upload_date)s|%(duration)s|%(channel)s", video.url],
        SEARCH_TIMEOUT,
    )
    if not result or result.returncode != 0:
        return video
    parts = (result.stdout or "").strip().split("|")
    if len(parts) < 3:
        return video
    raw_date, raw_duration, channel = parts[0], parts[1], parts[2]
    if re.fullmatch(r"\d{8}", raw_date or ""):
        try:
            video.published_at = datetime.strptime(raw_date, "%Y%m%d").replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    if raw_duration.isdigit():
        video.duration = int(raw_duration)
    if channel:
        video.channel = channel
    return video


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
        return segments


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
