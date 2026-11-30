"""Оркестрация полного цикла выпуска."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from app.budget import Budget
from app.collectors.news import NewsCollector
from app.collectors.youtube import Video
from app.config import Settings
from app.deepseek import DeepSeekClient
from app.pipeline.evidence import EvidenceCollector
from app.pipeline.select import dedupe, rank
from app.pipeline.write import DigestWriter
from app.store import Store
from app.telegram_format import chunk_for_telegram

log = logging.getLogger(__name__)

# Минимальная длительность видео, которое считаем выпуском: обзор дня, а не
# отдельный сюжет. Порог заодно экономит запросы метаданных — на каждое видео
# нужен отдельный запуск yt-dlp, а коротких сюжетов на каналах десятки.
MIN_BROADCAST_SECONDS = 420

WEEKDAYS_RU = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]
MONTHS_RU = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля",
             "августа", "сентября", "октября", "ноября", "декабря"]


@dataclass
class DigestResult:
    day: str
    parts: list[str] = field(default_factory=list)
    stories: int = 0
    articles: int = 0
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    text: str = ""
    videos: int = 0


def date_label(day: date) -> str:
    return f"{WEEKDAYS_RU[day.weekday()]}, {day.day} {MONTHS_RU[day.month - 1]} {day.year}"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data or {}


class Orchestrator:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.tz = ZoneInfo(settings.timezone)
        self.store = Store(settings.state_dir / "intel.db")

    def close(self) -> None:
        self.store.close()

    def today(self) -> date:
        return datetime.now(self.tz).date()

    def build_digest(self, force: bool = False) -> DigestResult:
        settings = self.settings
        settings.require_llm()
        now = datetime.now(self.tz)
        day = now.date().isoformat()

        if not force and self.store.digest_sent_on(day):
            raise RuntimeError(f"Выпуск за {day} уже отправлен")

        run_id = self.store.start_run(day)
        budget = Budget()
        client = DeepSeekClient(
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
            model=settings.deepseek_model,
            fallback_model=settings.deepseek_fallback_model,
        )
        stage = "collect"
        try:
            profile = load_json(settings.config_dir / "user_profile.json")
            sources = load_yaml(settings.config_dir / "sources.yaml")
            system_prompt = (settings.config_dir / "system_prompt_ru.md").read_text(encoding="utf-8")

            collector = NewsCollector(client, lookback_hours=settings.digest_lookback_hours)
            evidence = EvidenceCollector(client, self.store)

            # Видео первично: сначала находим и размечаем выпуски за сутки.
            # Только если видео нет — тратим время на полную текстовую сводку.
            stage = "videos"
            video_digest = self._collect_video_digest(client, profile)
            budget.add(*_drain(client))

            candidates = []
            stories = []
            if not video_digest.has_content:
                log.warning("Видео за сутки не найдено — собираю текстовую сводку")
                video_digest = None

                stage = "collect"
                raw = collector.collect(profile, sources)
                budget.add(*_drain(client))
                stage = "select"
                unique = dedupe(raw)
                ranked = rank(unique, settings.min_relevance, sources)
                candidates = [a for a in ranked if not self.store.article_seen(a.url)]
                log.info("Кандидатов: %s → после дедупликации %s → новых %s",
                         len(raw), len(unique), len(candidates))
                for art in candidates[:60]:
                    self.store.upsert_article(art)

                if candidates:
                    stage = "cluster"
                    stories = evidence.build_stories(candidates[:40], self.store.story_titles(30))
                    budget.add(*_drain(client))
                if stories:
                    stage = "verify"
                    stories = evidence.verify(stories, max_stories=8)
                    budget.add(*_drain(client))

            if video_digest is not None:
                # Текст — навигация по видео, а не пересказ
                from app.pipeline.video_first import render_video_digest

                text = render_video_digest(video_digest)
                if not text.strip():
                    raise RuntimeError("Не удалось собрать видеосводку")

                # Контекст из прессы: лёгкий сбор, без полной верификации
                stage = "context"
                try:
                    raw = collector.collect(profile, sources)
                    budget.add(*_drain(client))
                    unique = dedupe(raw)
                    ranked = rank(unique, settings.min_relevance, sources)
                    candidates = [a for a in ranked if not self.store.article_seen(a.url)]
                    for art in candidates[:60]:
                        self.store.upsert_article(art)
                except Exception as exc:  # noqa: BLE001
                    log.info("Пресса недоступна (%s) — выпуск только по видео", exc)
                    candidates = []

                context_notes = self._build_context_notes(client, candidates, video_digest)
                budget.add(*_drain(client))
                if context_notes:
                    text = f"{text}\n\n{context_notes}"
            else:
                stage = "write"
                if not stories:
                    raise RuntimeError(
                        "Ни видео, ни материалов прессы за сутки — выпуск собрать не из чего"
                    )
                writer = DigestWriter(client, system_prompt, profile)
                text, usage = writer.write(stories, now, date_label(now.date()))
                budget.add(*_drain(client))
                if not text.strip():
                    raise RuntimeError("Модель вернула пустой выпуск")

                stage = "review"
                text = writer.review(text)
                budget.add(*_drain(client))

            stage = "format"
            parts = chunk_for_telegram(text, int(profile.get("delivery", {}).get("telegram_chunk_target_chars", 3700)))
            if not parts:
                raise RuntimeError("Не удалось разбить выпуск на части")

            for story in stories:
                self.store.save_story(day, story)
            if video_digest is not None:
                # Пересборка не должна оставлять видео прошлых прогонов
                self.store.clear_videos(day)
                for match in video_digest.matches:
                    self.store.save_video(day, match.video.video_id, match.video.url,
                                          match.video.title, match.video.channel,
                                          match.video.duration, match.chapters)
            self.store.save_digest(
                day, "built", parts, settings.deepseek_model, budget.used_input, budget.used_output
            )
            budget.log_usage("выпуск готов")
            self.store.finish_run(
                run_id, "ok", stage="done", articles=len(candidates), stories=len(stories),
                input_tokens=budget.used_input, output_tokens=budget.used_output,
            )
            return DigestResult(
                day=day, parts=parts, stories=len(stories), articles=len(candidates),
                model=settings.deepseek_model, input_tokens=budget.used_input,
                output_tokens=budget.used_output, text=text,
                videos=len(video_digest.matches) if video_digest else 0,
            )
        except Exception as exc:
            self.store.finish_run(run_id, "failed", stage=stage, error=str(exc)[:1000])
            raise
        finally:
            client.close()

    def _collect_video_digest(self, client: DeepSeekClient, profile: dict):
        """Находит новостные выпуски за сутки и размечает их по таймкодам."""
        from app.collectors import youtube
        from app.pipeline.video_first import build_video_digest

        if not youtube.available():
            log.warning("YouTube: yt-dlp недоступен — видео пропущены")
            return _empty_digest()

        channels = [str(c).strip() for c in (profile.get("youtube_channels") or []) if c]
        videos: list[Video] = []
        if channels:
            # 24kz выкладывает десятки коротких сюжетов между выпусками, поэтому
            # утренний русский выпуск к полудню лежит глубоко в ленте (позиции 60-110).
            # Смотрим далеко, но обогащаем только длинные видео: запрос метаданных
            # на каждое видео — отдельный запуск yt-dlp, это дорого.
            videos = youtube.collect_channel_videos(channels, limit=120)
            videos = [v for v in videos if youtube.is_news_broadcast(v.title)]
            videos = [v for v in videos if (v.duration or 0) >= MIN_BROADCAST_SECONDS]
            log.info("YouTube: длинных новостных выпусков на каналах %s", len(videos))

        if not videos:
            log.info("YouTube: на отслеживаемых каналах выпусков нет")
            return _empty_digest()

        # Свежесть: выпуск за последние сутки, с запасом на часовые пояса
        videos = youtube.filter_fresh(youtube.enrich_all(videos), max_days=2)

        # Язык по заголовку — уже после enrich: flat-playlist отдаёт английские
        # локализованные заголовки, по ним русский выпуск не отличить.
        before = len(videos)
        videos = [v for v in videos if youtube.title_language(v.title) == "ru"]
        if before != len(videos):
            log.info("YouTube: отсеяно по языку %s из %s", before - len(videos), before)

        if not videos:
            log.info("YouTube: свежих русских выпусков нет")
            return _empty_digest()

        # Самые свежие — первыми: нужен последний вышедший выпуск
        videos.sort(key=lambda v: v.published_at or datetime.min.replace(tzinfo=timezone.utc),
                    reverse=True)
        return build_video_digest(client, videos)

    def _build_context_notes(self, client: DeepSeekClient, articles, video_digest) -> str:
        """Короткий текстовый контекст к событиям из видео.

        Не пересказывает видео, а добавляет то, чего в нём нет: цифры, фон,
        реакцию официальных органов — по материалам из RSS.
        """
        from app.pipeline.video_first import CONTEXT_PROMPT

        if not articles or not video_digest.events:
            return ""

        event_titles = [e.title for e in video_digest.events]
        payload = [
            {"title": (getattr(a, "title", "") or "")[:160],
             "summary": (getattr(a, "snippet", "") or "")[:300],
             "sources": [getattr(a, "domain", "")] if getattr(a, "domain", "") else []}
            for a in articles[:20]
        ]
        prompt = CONTEXT_PROMPT.format(
            events="\n".join(f"- {t}" for t in event_titles),
            stories=_json_dump(payload),
        )
        try:
            result = client.chat(
                [{"role": "user", "content": prompt}],
                thinking=False, json_mode=True, temperature=0.2,
            )
            from app.deepseek import extract_json

            data = extract_json(result.text)
        except Exception as exc:  # noqa: BLE001
            log.info("Контекст к видео не собран (%s)", exc)
            return ""

        items = data.get("notes") or []
        if not items:
            return ""
        lines = ["ЧТО ДОБАВИТЬ К ВИДЕО"]
        for item in items[:8]:
            event = str(item.get("event") or "").strip()
            note = str(item.get("note") or "").strip()
            if not event or not note:
                continue
            lines.append("")
            lines.append(f"{event}")
            lines.append(f"   {note}")
            sources = item.get("sources") or []
            if sources:
                lines.append("   " + ", ".join(str(s) for s in sources[:3]))
        return "\n".join(lines) if len(lines) > 1 else ""

    def deliver(self, result: DigestResult) -> int:
        from app.delivery.telegram import TelegramClient
        settings = self.settings
        if settings.dry_run:
            log.info("DRY_RUN=true — отправка пропущена")
            return 0
        settings.require_telegram()
        digest_id = self.store._digest_id(result.day)
        with TelegramClient(settings.telegram_bot_token, settings.telegram_chat_id) as tg:
            sent = tg.send_chunks(result.parts, store=self.store, digest_id=digest_id, day=result.day)
        self.store.mark_digest_delivered(result.day)
        return sent

    def run_once(self, force: bool = False) -> DigestResult:
        # Если выпуск уже собран, но не доставлен — досылаем сохранённые части,
        # а не генерируем новый текст: иначе отправленное и новое разойдутся.
        day = self.today().isoformat()
        status = self.store.digest_status(day)
        if not force and status == "built":
            saved = self.store.saved_parts(day)
            if saved:
                log.info("Найден недоставленный выпуск за %s — продолжаю доставку", day)
                result = DigestResult(day=day, parts=saved)
                if not self.settings.dry_run:
                    self.deliver(result)
                return result

        result = self.build_digest(force=force)
        if not self.settings.dry_run:
            self.deliver(result)
        return result


def _drain(client: DeepSeekClient) -> tuple[int, int]:
    """Забирает накопленный расход токенов и обнуляет счётчик клиента."""
    input_tokens, output_tokens = client.total_input_tokens, client.total_output_tokens
    client.total_input_tokens = 0
    client.total_output_tokens = 0
    return input_tokens, output_tokens


def _empty_digest():
    """Пустой результат сбора видео."""
    from app.pipeline.video_first import VideoDigest

    return VideoDigest()


def _json_dump(value) -> str:
    return json.dumps(value, ensure_ascii=False, indent=1)
