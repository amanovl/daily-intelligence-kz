from datetime import datetime, timezone

from app.models import Article, normalize_url, parse_datetime, strip_tracking_query


def test_normalize_url_removes_www_and_slash():
    assert normalize_url("https://www.Kursiv.media/post/1/") == "kursiv.media/post/1"
    assert normalize_url("https://kursiv.media/post/1") == "kursiv.media/post/1"


def test_normalize_url_strips_html_suffix():
    assert normalize_url("https://tengrinews.kz/news/123.html") == "tengrinews.kz/news/123"


def test_strip_tracking_keeps_real_params():
    cleaned = strip_tracking_query("https://a.kz/x?id=5&utm_source=tg&fbclid=abc")
    assert "id=5" in cleaned
    assert "utm_source" not in cleaned
    assert "fbclid" not in cleaned


def test_parse_datetime_z_suffix():
    dt = parse_datetime("2026-11-30T09:15:00Z")
    assert dt == datetime(2026, 11, 30, 9, 15, tzinfo=timezone.utc)


def test_parse_datetime_naive_gets_utc():
    dt = parse_datetime("2026-11-30T09:15:00")
    assert dt.tzinfo is not None


def test_parse_datetime_garbage_returns_none():
    assert parse_datetime("не дата") is None
    assert parse_datetime(None) is None


def test_article_domain():
    art = Article(url="https://www.inform.kz/article/1", title="x")
    assert art.domain == "inform.kz"


def test_published_and_event_dates_are_separate():
    art = Article(
        url="https://example.com/a",
        title="t",
        published_at=datetime(2026, 11, 30, tzinfo=timezone.utc),
        event_at=datetime(2026, 11, 27, tzinfo=timezone.utc),
    )
    assert art.published_at != art.event_at
