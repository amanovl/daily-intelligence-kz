from datetime import datetime, timedelta, timezone

from app.collectors.youtube import Video, filter_fresh


def _v(days_ago=None, vid="x"):
    published = None if days_ago is None else datetime.now(timezone.utc) - timedelta(days=days_ago)
    return Video(video_id=vid, title="t", channel="c", duration=100,
                 url=f"https://youtu.be/{vid}", published_at=published)


def test_fresh_keeps_recent():
    assert len(filter_fresh([_v(1, "a"), _v(3, "b")], max_days=7)) == 2


def test_fresh_drops_old():
    assert [v.video_id for v in filter_fresh([_v(30, "old")], max_days=7)] == []


def test_fresh_keeps_undated():
    assert len(filter_fresh([_v(None, "nodate")], max_days=7)) == 1


def test_published_day_format():
    v = _v(0, "a")
    assert v.published_day is not None
    assert len(v.published_day) == 10
