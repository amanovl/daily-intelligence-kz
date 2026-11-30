import json
from datetime import datetime, timezone

import httpx
import pytest

from app.collectors import youtube
from app.collectors.youtube import (
    Video, _parse_json3, format_timestamp, transcript_to_text,
)
from app.deepseek import DeepSeekClient
from app.models import Story
from app.pipeline.youtube_link import (
    _to_seconds, build_chapters, match_videos, render_videos, video_queries,
)


def test_format_timestamp():
    assert format_timestamp(0) == "0:00"
    assert format_timestamp(65_000) == "1:05"
    assert format_timestamp(3_725_000) == "1:02:05"


def test_to_seconds_variants():
    assert _to_seconds("1:05") == 65
    assert _to_seconds("1:02:05") == 3725
    assert _to_seconds(42) == 42
    assert _to_seconds("ерунда") is None
    assert _to_seconds("") is None


def test_parse_json3_dedupes_adjacent():
    data = {"events": [
        {"tStartMs": 0, "segs": [{"utf8": "Привет"}]},
        {"tStartMs": 500, "segs": [{"utf8": " мир"}]},
        {"tStartMs": 60000, "segs": [{"utf8": "Второй блок"}]},
    ]}
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "a.json3"
        p.write_text(json.dumps(data), encoding="utf-8")
        segs = _parse_json3(p)
    assert len(segs) == 2
    assert "Привет" in segs[0][1] and "мир" in segs[0][1]
    assert segs[1][0] == 60000


def test_parse_json3_broken_file():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "b.json3"
        p.write_text("не json", encoding="utf-8")
        assert _parse_json3(p) == []


def test_transcript_to_text_has_timecodes():
    segs = [(0, "начало"), (50_000, "середина"), (120_000, "конец")]
    text = transcript_to_text(segs)
    assert "[0:00]" in text
    assert "[0:50]" in text
    assert "середина" in text


def test_video_queries_include_stories_and_kazakhstan():
    stories = [Story(title="Нацбанк сохранил ставку", category="x", summary="")]
    queries = video_queries(stories, {"topic_priorities": []})
    joined = " ".join(queries).lower()
    assert "нацбанк" in joined
    assert "казахстан" in joined


def test_video_queries_unique_and_limited():
    stories = [Story(title=f"Сюжет {i}", category="x", summary="") for i in range(10)]
    queries = video_queries(stories, {"topic_priorities": []})
    assert len(queries) <= 6
    assert len(queries) == len({q.lower() for q in queries})


def _fake(handler) -> DeepSeekClient:
    return DeepSeekClient("k", client=httpx.Client(transport=httpx.MockTransport(handler)))


def _video(vid="abc123", dur=600):
    return Video(video_id=vid, title="Обзор новостей Казахстана",
                 channel="24 KZ", duration=dur,
                 url=f"https://www.youtube.com/watch?v={vid}",
                 published_at=datetime.now(timezone.utc))


def test_match_videos_filters_hallucinations():
    def handler(request):
        body = json.loads(request.content)
        assert "matches" not in body  # это запрос, не ответ
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({
            "matches": [
                {"video_id": "abc123", "story_titles": ["Сюжет про ставку"], "reason": "совпадает"},
                {"video_id": "не существует", "story_titles": ["Сюжет про ставку"], "reason": "выдумка"},
            ]})}}]})

    stories = [Story(title="Сюжет про ставку", category="x", summary="")]
    matches = match_videos(_fake(handler), stories, [_video()])
    assert len(matches) == 1
    assert matches[0].video.video_id == "abc123"


def test_match_videos_drops_unknown_story_titles():
    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({
            "matches": [{"video_id": "abc123", "story_titles": ["Другой сюжет"]}]})}}]})

    stories = [Story(title="Сюжет про ставку", category="x", summary="")]
    assert match_videos(_fake(handler), stories, [_video()]) == []


def test_match_videos_empty_inputs():
    assert match_videos(_fake(lambda r: httpx.Response(200)), [], [_video()]) == []
    assert match_videos(_fake(lambda r: httpx.Response(200)),
                        [Story(title="x", category="c", summary="")], []) == []


def test_build_chapters_parses_timecodes():
    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({
            "chapters": [
                {"story_title": "Сюжет про ставку", "start": "1:10", "end": "4:20", "what": "решение Нацбанка"},
                {"story_title": "Сюжет про ставку", "start": "9:00", "end": "5:00", "what": "битый отрезок"},
            ]})}}]})

    video = _video(dur=600)
    video.transcript = [(0, "текст")]
    match = type("M", (), {"video": video, "story_titles": ["Сюжет про ставку"],
                           "chapters": [], "reason": ""})()
    from app.pipeline.youtube_link import VideoMatch
    match = VideoMatch(video=video, story_titles=["Сюжет про ставку"])
    stories = [Story(title="Сюжет про ставку", category="x", summary="")]
    result = build_chapters(_fake(handler), match, stories)
    assert len(result.chapters) == 1
    assert result.chapters[0]["start"] == 70
    assert result.chapters[0]["start_label"] == "1:10"
    assert "t=70s" in result.chapters[0]["link"]


def test_build_chapters_clamps_to_duration():
    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({
            "chapters": [{"story_title": "Сюжет", "start": "1:00", "end": "99:00"}]})}}]})

    from app.pipeline.youtube_link import VideoMatch
    video = _video(dur=600)
    video.transcript = [(0, "т")]
    match = VideoMatch(video=video, story_titles=["Сюжет"])
    result = build_chapters(_fake(handler), match,
                            [Story(title="Сюжет", category="x", summary="")])
    assert result.chapters[0]["end"] == 600


def test_render_videos_contains_timecodes_and_links():
    from app.pipeline.youtube_link import VideoMatch
    video = _video()
    match = VideoMatch(video=video, story_titles=["Сюжет"], chapters=[{
        "story_title": "Сюжет", "start": 70, "end": 200,
        "start_label": "1:10", "end_label": "3:20", "what": "о ставке",
        "link": f"{video.url}&t=70s",
    }])
    block = render_videos([match])
    assert "ВИДЕО ПО ЭТОЙ СВОДКЕ" in block
    assert "1:10–3:20" in block
    assert "youtube.com" in block
    assert "t=70s" in block


def test_render_videos_empty():
    assert render_videos([]) == ""


def test_youtube_available_flag():
    # yt-dlp есть в PATH в CI и на рабочей машине; проверяем, что не падает
    assert isinstance(youtube.available(), bool)


def test_title_language_russian():
    assert youtube.title_language("Выпуск новостей 10:00 от 30.11.2026") == "ru"
    assert youtube.title_language("Новости Казахстана | 30.11.2026") == "ru"
    assert youtube.title_language("Главные новости | 27.11.2026") == "ru"


def test_title_language_kazakh():
    assert youtube.title_language("30 қараша 2026 жыл - 15:00 жаңалықтар топтамасы") == "kk"
    assert youtube.title_language("Басты жаңалықтар | 27.11.2026") == "kk"
    # «Басты» = «главные» по-казахски: латиницы в заголовке нет, но это не русский
    assert youtube.title_language("Басты prime 28.11.2026") == "kk"
    assert youtube.title_language("Жаңалықтар: Таңғы шығарылым 30.11.26") == "kk"


def test_title_language_english():
    assert youtube.title_language("2:00 PM News Bulletin for 11/30/2026") == "en"
    assert youtube.title_language("Kazakhstan News | 11/30/2026") == "en"


def test_title_language_empty():
    assert youtube.title_language("") == "unknown"


def test_enrich_prefers_exact_timestamp(monkeypatch):
    """Точное время публикации важнее даты: выпуски 24kz идут каждые 2 часа."""
    class Result:
        returncode = 0
        # 2026-11-30 10:00 по Алматы = 05:00 UTC = 1764478800
        stdout = "20261130|2760|Телеканал 24kz|1764478800|1764478800\n"

    monkeypatch.setattr(youtube, "_run", lambda *a, **k: Result())
    video = youtube.Video(video_id="x", title="t", channel="", duration=0,
                          url="https://youtu.be/x")
    enriched = youtube.enrich_metadata(video)
    assert enriched.published_at is not None
    # Время сохранено, а не обнулено до полуночи
    assert enriched.published_at.hour == 5
    assert enriched.published_at.minute == 0
    assert enriched.duration == 2760


def test_enrich_falls_back_to_date(monkeypatch):
    class Result:
        returncode = 0
        stdout = "20261130|600|Канал||\n"

    monkeypatch.setattr(youtube, "_run", lambda *a, **k: Result())
    video = youtube.Video(video_id="x", title="t", channel="", duration=0,
                          url="https://youtu.be/x")
    enriched = youtube.enrich_metadata(video)
    assert enriched.published_at is not None
    assert enriched.published_at.day == 30
    assert enriched.duration == 600


def test_enrich_replaces_english_flat_title(monkeypatch):
    """flat-playlist отдаёт английский заголовок — enrich должен дать русский."""
    class Result:
        returncode = 0
        stdout = "20261130|2760|Телеканал 24kz|1764478800|1764478800|Выпуск новостей 10:00 от 30.11.2026\n"

    monkeypatch.setattr(youtube, "_run", lambda *a, **k: Result())
    video = youtube.Video(video_id="x", title="10:00 AM News Bulletin", channel="",
                          duration=0, url="https://youtu.be/x")
    enriched = youtube.enrich_metadata(video)
    assert enriched.title == "Выпуск новостей 10:00 от 30.11.2026"
    assert youtube.title_language(enriched.title) == "ru"


def test_enrich_keeps_title_when_print_lacks_it(monkeypatch):
    class Result:
        returncode = 0
        stdout = "20261130|600|Канал||\n"

    monkeypatch.setattr(youtube, "_run", lambda *a, **k: Result())
    video = youtube.Video(video_id="x", title="Исходный заголовок", channel="",
                          duration=0, url="https://youtu.be/x")
    assert youtube.enrich_metadata(video).title == "Исходный заголовок"
