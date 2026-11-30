"""Оркестрация полного цикла выпуска."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from app.budget import Budget
from app.collectors.news import NewsCollector
from app.config import Settings
from app.deepseek import DeepSeekClient
from app.pipeline.evidence import EvidenceCollector
from app.pipeline.select import dedupe, rank
from app.pipeline.write import DigestWriter
from app.store import Store
from app.telegram_format import chunk_for_telegram

log = logging.getLogger(__name__)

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
            raw = collector.collect(profile, sources)
            budget.add(*_drain(client))
            stage = "select"
            unique = dedupe(raw)
            ranked = rank(unique, settings.min_relevance, sources)
            candidates = [a for a in ranked if not self.store.article_seen(a.url)]
            log.info("Кандидатов: %s → после дедупликации %s → новых %s", len(raw), len(unique), len(candidates))
            if not candidates:
                raise RuntimeError("Не найдено новых материалов за период")
            for art in candidates[:60]:
                self.store.upsert_article(art)

            evidence = EvidenceCollector(client, self.store)
            stage = "cluster"
            stories = evidence.build_stories(candidates[:40], self.store.story_titles(30))
            budget.add(*_drain(client))
            if not stories:
                raise RuntimeError("Модель не выделила сюжетов")

            stage = "verify"
            stories = evidence.verify(stories, max_stories=8)
            budget.add(*_drain(client))

            stage = "write"
            writer = DigestWriter(client, system_prompt, profile)
            text, usage = writer.write(stories, now, date_label(now.date()))
            budget.add(*_drain(client))
            if not text.strip():
                raise RuntimeError("Модель вернула пустой выпуск")

            stage = "review"
            text = writer.review(text)
            budget.add(*_drain(client))

            stage = "youtube"
            video_block, video_matches = self._build_video_block(
                client, stories, profile, system_prompt
            )
            budget.add(*_drain(client))
            if video_block:
                text = f"{text}\n\n{video_block}"

            stage = "format"
            parts = chunk_for_telegram(text, int(profile.get("delivery", {}).get("telegram_chunk_target_chars", 3700)))
            if not parts:
                raise RuntimeError("Не удалось разбить выпуск на части")

            for story in stories:
                self.store.save_story(day, story)
            for match in video_matches:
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
                output_tokens=budget.used_output, text=text, videos=len(video_matches),
            )
        except Exception as exc:
            self.store.finish_run(run_id, "failed", stage=stage, error=str(exc)[:1000])
            raise
        finally:
            client.close()

    def _build_video_block(self, client: DeepSeekClient, stories, profile: dict, system_prompt: str):
        """Ищет видео по сюжетам сводки, строит главы по таймкодам."""
        from app.collectors import youtube
        from app.pipeline.youtube_link import (
            build_chapters, match_videos, render_videos, video_queries,
        )

        if not youtube.available():
            log.warning("YouTube: yt-dlp не установлен — блок видео пропущен")
            return "", []
        if not stories:
            return "", []

        queries = video_queries(stories, profile, day_label=date_label(self.today()))
        videos = youtube.search_videos(queries, per_query=8, max_days=3)
        if not videos:
            log.info("YouTube: ничего не найдено за последние дни")
            return "", []

        videos = youtube.filter_fresh(youtube.enrich_all(videos), max_days=7)
        if not videos:
            log.info("YouTube: все найденные видео старше недели")
            return "", []

        matches = match_videos(client, stories, videos)
        if not matches:
            return "", []

        from app.pipeline.youtube_link import profile_keywords, topic_relevance, transcript_usable

        keywords = profile_keywords(profile)
        usable = []
        for match in matches:
            segments = youtube.fetch_transcript(match.video)
            ok, reason = transcript_usable(segments)
            if not ok:
                log.info("YouTube: %s пропущено — %s", match.video.video_id, reason)
                continue
            score = topic_relevance(segments, keywords)
            log.info("YouTube: %s релевантность профилю %.0f%%", match.video.video_id, score * 100)
            usable.append(match)
        if not usable:
            log.info("YouTube: ни одного видео с годной расшифровкой")
            return "", []

        for match in usable:
            build_chapters(client, match, stories)

        block = render_videos(usable)
        return block, usable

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
