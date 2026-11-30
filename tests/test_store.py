from datetime import datetime, timezone
from pathlib import Path

from app.models import Article
from app.store import Store


def _store(tmp_path: Path) -> Store:
    return Store(tmp_path / "intel.db")


def test_article_upsert_is_idempotent(tmp_path):
    store = _store(tmp_path)
    art = Article(url="https://a.kz/1", title="Новость", relevance=1.0)
    first = store.upsert_article(art)
    second = store.upsert_article(Article(url="https://www.a.kz/1/", title="Новость", relevance=1.0))
    assert first == second
    store.close()


def test_article_seen_window(tmp_path):
    store = _store(tmp_path)
    store.upsert_article(Article(url="https://a.kz/1", title="Новость"))
    assert store.article_seen("https://a.kz/1") is True
    assert store.article_seen("https://a.kz/1", within_days=365) is True
    assert store.article_seen("https://never-seen.kz/x") is False
    store.close()


def test_digest_sent_blocked_for_same_day(tmp_path):
    store = _store(tmp_path)
    day = "2026-11-30"
    assert store.digest_sent_on(day) is False
    store.save_digest(day, "built", ["часть 1"], "deepseek-flash", 10, 20)
    assert store.digest_sent_on(day) is False
    store.mark_digest_delivered(day)
    assert store.digest_sent_on(day) is True
    store.close()


def test_partial_delivery_marks_parts(tmp_path):
    store = _store(tmp_path)
    day = "2026-11-30"
    store.save_digest(day, "built", ["a", "b", "c"], "deepseek-flash", 0, 0)
    digest_id = store._digest_id(day)
    store.mark_part_sent(digest_id, 1, "111")
    pending = store.pending_parts(day)
    assert [row["part_no"] for row in pending] == [2, 3]
    store.mark_part_sent(digest_id, 2, "222")
    assert [row["part_no"] for row in store.pending_parts(day)] == [3]
    store.close()


def test_saved_parts_roundtrip(tmp_path):
    store = _store(tmp_path)
    store.save_digest("2026-11-30", "built", ["один", "два"], "m", 0, 0)
    assert store.saved_parts("2026-11-30") == ["один", "два"]
    store.close()


def test_rebuild_replaces_parts_instead_of_appending(tmp_path):
    """Пересборка с меньшим числом частей не должна оставлять хвост старого выпуска."""
    store = _store(tmp_path)
    store.save_digest("2026-11-30", "built", ["a", "b", "c", "d", "e"], "m", 0, 0)
    store.save_digest("2026-11-30", "built", ["новый1", "новый2"], "m", 0, 0)

    parts = store.saved_parts("2026-11-30")
    assert parts == ["новый1", "новый2"]


def test_rebuild_keeps_parts_bound_to_real_digest(tmp_path):
    """Части должны лежать в записи выпуска, а не в осиротевшей строке."""
    import sqlite3

    store = _store(tmp_path)
    store.save_digest("2026-11-30", "built", ["текст"], "m", 0, 0)
    store.save_digest("2026-11-30", "built", ["новый"], "m", 0, 0)

    digest_id = store._digest_id("2026-11-30")
    orphan = sqlite3.connect(store.path).execute(
        "SELECT COUNT(*) FROM digest_parts WHERE digest_id != ?", (digest_id,)
    ).fetchone()[0]
    store.close()
    assert orphan == 0


def test_clear_videos_removes_only_that_day(tmp_path):
    store = _store(tmp_path)
    store.save_video("2026-11-30", "old", "u1", "Старый выпуск", "24kz", 600, [])
    store.save_video("2026-11-30", "keep", "u2", "Новый выпуск", "24kz", 600, [])
    store.save_video("2026-11-29", "prev", "u3", "Вчерашний", "24kz", 600, [])

    store.clear_videos("2026-11-30")

    ids = [r["video_id"] for r in store.videos_for_day("2026-11-30")]
    assert ids == []
    assert len(store.videos_for_day("2026-11-29")) == 1
    store.close()


def test_run_spend_accumulates(tmp_path):
    store = _store(tmp_path)
    run = store.start_run("2026-11-30")
    store.finish_run(run, "ok", input_tokens=100, output_tokens=50)
    second = store.start_run("2026-11-30")
    store.finish_run(second, "ok", input_tokens=10, output_tokens=5)
    assert store.spend_today("2026-11-30") == (110, 55)
    store.close()


def test_settings_persist(tmp_path):
    store = _store(tmp_path)
    store.set_setting("paused", "1")
    assert store.get_setting("paused") == "1"
    assert store.get_setting("missing", "default") == "default"
    store.close()
