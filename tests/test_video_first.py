import json
from datetime import datetime, timezone

import httpx
import pytest

from app.collectors.youtube import Video
from app.deepseek import DeepSeekClient
from app.pipeline.video_first import (
    Event, VideoDigest, _label_to_seconds, _seconds_to_label, build_video_digest,
    merge_events, render_video_digest,
)
from app.pipeline.youtube_link import VideoMatch


def _fake(handler) -> DeepSeekClient:
    return DeepSeekClient("k", client=httpx.Client(transport=httpx.MockTransport(handler)))


def _video(vid="v1", duration=1800):
    return Video(video_id=vid, title="Выпуск новостей 14:00",
                 channel="Телеканал 24kz", duration=duration,
                 url=f"https://www.youtube.com/watch?v={vid}",
                 published_at=datetime.now(timezone.utc),
                 transcript=[(0, "текст расшифровки")])


def _chapters(n=5):
    return [{"title": f"Сюжет {i}", "start": i * 60, "end": (i + 1) * 60,
             "start_label": f"{i}:00", "end_label": f"{i+1}:00",
             "summary": f"сводка {i}", "link": f"https://youtu.be/x&t={i*60}s"}
            for i in range(n)]


# Реалистичная расшифровка: проходит фильтр качества (кириллица, длина, слова)
_GOOD_TEXT = (
    "Национальный банк Казахстана принял решение сохранить базовую ставку на уровне "
    "шестнадцати процентов годовых. Это решение объясняется замедлением инфляции и "
    "стабильной ситуацией на валютном рынке. Председатель отметил, что тенге укрепился "
    "относительно доллара за последний месяц, а золотовалютные резервы выросли. "
    "Экономисты ожидают сохранения ставки до конца года. Правительство также обсудило "
    "бюджет на следующий год и новые инвестиционные проекты в энергетике и логистике. "
    "Отдельно были озвучены планы по цифровой инфраструктуре и развитию транспорта. "
    "В ходе обсуждения поднимались вопросы поддержки малого и среднего бизнеса, "
    "субсидирования сельского хозяйства и развития транспортных коридоров через Каспий. "
)
GOOD_TRANSCRIPT = [(i * 1000, _GOOD_TEXT) for i in range(50)]


def test_label_to_seconds():
    assert _label_to_seconds("1:05") == 65
    assert _label_to_seconds("1:02:05") == 3725
    assert _label_to_seconds("") == 0
    assert _label_to_seconds("мусор") == 0


def test_seconds_to_label():
    assert _seconds_to_label(0) == "0:00"
    assert _seconds_to_label(65) == "1:05"
    assert _seconds_to_label(3725) == "1:02:05"


def test_build_video_digest_rejects_thin_broadcast(monkeypatch):
    calls = []

    monkeypatch.setattr("app.collectors.youtube.fetch_transcript_with_asr",
                        lambda v, **k: GOOD_TRANSCRIPT)
    monkeypatch.setattr("app.pipeline.video_first.segment_broadcast",
                        lambda client, video: calls.append(video.video_id) or _chapters(2))

    digest = build_video_digest(_fake(lambda r: httpx.Response(200)), [_video()])
    assert digest.matches == []
    assert not digest.has_content
    assert calls == ["v1"]


def test_build_video_digest_keeps_rich_broadcast(monkeypatch):
    monkeypatch.setattr("app.collectors.youtube.fetch_transcript_with_asr",
                        lambda v, **k: GOOD_TRANSCRIPT)
    monkeypatch.setattr("app.pipeline.video_first.segment_broadcast",
                        lambda c, v: _chapters(6))
    monkeypatch.setattr("app.pipeline.video_first.merge_events",
                        lambda c, m: [Event(title="Событие", summary="что-то")])
    digest = build_video_digest(_fake(lambda r: httpx.Response(200)), [_video()])
    assert digest.has_content
    assert len(digest.matches) == 1


def test_build_video_digest_skips_video_without_transcript(monkeypatch):
    monkeypatch.setattr("app.collectors.youtube.fetch_transcript_with_asr",
                        lambda v, **k: [])
    monkeypatch.setattr("app.pipeline.video_first.segment_broadcast",
                        lambda c, v: pytest.fail("разметка не должна вызываться"))
    digest = build_video_digest(_fake(lambda r: httpx.Response(200)), [_video()])
    assert not digest.has_content


def test_build_video_digest_respects_broadcast_limit(monkeypatch):
    monkeypatch.setattr("app.collectors.youtube.fetch_transcript_with_asr",
                        lambda v, **k: GOOD_TRANSCRIPT)
    monkeypatch.setattr("app.pipeline.video_first.segment_broadcast",
                        lambda c, v: _chapters(6))
    monkeypatch.setattr("app.pipeline.video_first.merge_events", lambda c, m: [])
    videos = [_video(f"v{i}") for i in range(6)]
    digest = build_video_digest(_fake(lambda r: httpx.Response(200)), videos, max_broadcasts=2)
    assert len(digest.matches) == 2


def test_build_video_digest_empty_input():
    assert not build_video_digest(_fake(lambda r: httpx.Response(200)), []).has_content


def test_merge_events_parses_answer():
    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({
            "events": [
                {"title": "Выборы в маслихаты", "summary": "явка 58%",
                 "why": "местные бюджеты", "video_index": 0, "start": "4:20"},
            ]})}}]})

    match = VideoMatch(video=_video(), chapters=_chapters(5))
    events = merge_events(_fake(handler), [match])
    assert len(events) == 1
    assert events[0].title == "Выборы в маслихаты"
    assert events[0].start == 260
    assert events[0].start_label == "4:20"
    assert "t=260s" in events[0].link


def test_merge_events_fixes_bad_video_index():
    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({
            "events": [{"title": "Событие", "video_index": 99, "start": "1:00"}]})}}]})

    events = merge_events(_fake(handler), [VideoMatch(video=_video(), chapters=_chapters(5))])
    assert events[0].video_index == 0  # приведено к существующему


def test_merge_events_falls_back_on_error():
    def handler(request):
        return httpx.Response(500, json={"error": "boom"})

    match = VideoMatch(video=_video(), chapters=_chapters(4))
    events = merge_events(_fake(handler), [match])
    assert len(events) == 4  # взяты главы первого выпуска
    assert events[0].title == "Сюжет 0"


def test_merge_events_skips_empty_titles():
    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({
            "events": [{"title": "", "start": "1:00"},
                       {"title": "Нормальное", "start": "2:00"}]})}}]})

    events = merge_events(_fake(handler), [VideoMatch(video=_video(), chapters=_chapters(3))])
    assert [e.title for e in events] == ["Нормальное"]


def test_render_empty_digest():
    assert render_video_digest(VideoDigest()) == ""


def test_render_digest_has_events_and_full_markup():
    match = VideoMatch(video=_video(), chapters=_chapters(3))
    digest = VideoDigest(
        matches=[match],
        events=[Event(title="Выборы", summary="явка 58%", why="бюджеты",
                      start=260, start_label="4:20", link="https://youtu.be/x&t=260s")],
    )
    text = render_video_digest(digest)
    assert "ГЛАВНОЕ ЗА ДЕНЬ" in text
    assert "Выборы" in text
    assert "Почему важно: бюджеты" in text
    assert "с 4:20" in text
    assert "ПОЛНАЯ РАЗМЕТКА" in text
    assert "t=260s" in text


def test_render_digest_without_events_still_shows_markup():
    digest = VideoDigest(matches=[VideoMatch(video=_video(), chapters=_chapters(3))])
    text = render_video_digest(digest)
    assert "ПОЛНАЯ РАЗМЕТКА" in text
    assert "ГЛАВНОЕ ЗА ДЕНЬ" not in text
