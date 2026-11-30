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
