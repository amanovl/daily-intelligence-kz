"""SQLite-хранилище: история статей, сюжетов, выпусков и прогонов.

Файл state/intel.db. Каталог монтируется как volume в Docker/GitHub Actions.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.models import Article, Story, normalize_url

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    url TEXT NOT NULL,
    url_key TEXT NOT NULL,
    title TEXT,
    snippet TEXT,
    site TEXT,
    published_at TEXT,
    event_at TEXT,
    category TEXT,
    relevance REAL DEFAULT 0,
    authority INTEGER DEFAULT -1,
    source_kind TEXT,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_articles_url_key ON articles(url_key);
CREATE INDEX IF NOT EXISTS idx_articles_published ON articles(published_at);

CREATE TABLE IF NOT EXISTS stories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    day TEXT NOT NULL,
    title TEXT NOT NULL,
    category TEXT,
    summary TEXT,
    score REAL DEFAULT 0,
    urls TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_stories_day ON stories(day);

CREATE TABLE IF NOT EXISTS digests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    day TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL,
    parts INTEGER DEFAULT 0,
    chars INTEGER DEFAULT 0,
    model TEXT,
    input_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    created_at TEXT NOT NULL,
    delivered_at TEXT
);

CREATE TABLE IF NOT EXISTS digest_parts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    digest_id INTEGER NOT NULL,
    part_no INTEGER NOT NULL,
    total INTEGER NOT NULL,
    text TEXT NOT NULL,
    status TEXT NOT NULL,
    message_id TEXT,
    UNIQUE (digest_id, part_no)
);

CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    day TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    stage TEXT,
    articles INTEGER DEFAULT 0,
    stories INTEGER DEFAULT 0,
    input_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    error TEXT
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS videos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    day TEXT NOT NULL,
    video_id TEXT NOT NULL,
    url TEXT NOT NULL,
    title TEXT,
    channel TEXT,
    duration INTEGER,
    chapters TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (day, video_id)
);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json(value) -> str:
    import json
    return json.dumps(value, ensure_ascii=False)


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat(timespec="seconds") if dt else None


class Store:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", ("schema_version", str(SCHEMA_VERSION))
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------- статьи
    def upsert_article(self, article: Article) -> int:
        key = article.url_key
        now = _now_iso()
        existing = self.conn.execute(
            "SELECT id FROM articles WHERE url_key = ?", (key,)
        ).fetchone()
        if existing:
            self.conn.execute(
                """UPDATE articles SET title = COALESCE(NULLIF(?, ''), title),
                       snippet = COALESCE(NULLIF(?, ''), snippet),
                       relevance = MAX(relevance, ?), last_seen = ? WHERE id = ?""",
                (article.title, article.snippet, article.relevance, now, existing["id"]),
            )
            self.conn.commit()
            return int(existing["id"])
        cur = self.conn.execute(
            """INSERT INTO articles
               (url, url_key, title, snippet, site, published_at, event_at, category,
                relevance, authority, source_kind, first_seen, last_seen)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                article.url, key, article.title, article.snippet, article.site_name,
                _iso(article.published_at), _iso(article.event_at), article.category,
                article.relevance, article.authority, article.source_kind, now, now,
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def article_seen(self, url: str, within_days: int = 365) -> bool:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=within_days)).isoformat(timespec="seconds")
        row = self.conn.execute(
            "SELECT 1 FROM articles WHERE url_key = ? AND last_seen >= ? LIMIT 1",
            (normalize_url(url), cutoff),
        ).fetchone()
        return row is not None

    def recent_titles(self, within_days: int = 14) -> list[str]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=within_days)).isoformat(timespec="seconds")
        rows = self.conn.execute(
            "SELECT title FROM articles WHERE last_seen >= ? AND title IS NOT NULL", (cutoff,)
        ).fetchall()
        return [r["title"] for r in rows]

    # ------------------------------------------------------------- сюжеты
    def save_story(self, day: str, story: Story) -> int:
        cur = self.conn.execute(
            """INSERT INTO stories (day, title, category, summary, score, urls, created_at)
               VALUES (?,?,?,?,?,?,?)""",
            (day, story.title, story.category, story.summary, story.score, "\n".join(story.urls), _now_iso()),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def save_video(self, day: str, video_id: str, url: str, title: str,
                   channel: str, duration: int, chapters: list[dict]) -> None:
        self.conn.execute(
            """INSERT INTO videos (day, video_id, url, title, channel, duration, chapters, created_at)
               VALUES (?,?,?,?,?,?,?,?)
               ON CONFLICT(day, video_id) DO UPDATE SET
                 url=excluded.url, title=excluded.title, channel=excluded.channel,
                 duration=excluded.duration, chapters=excluded.chapters""",
            (day, video_id, url, title, channel, duration, _json(chapters), _now_iso()),
        )
        self.conn.commit()

    def clear_videos(self, day: str) -> None:
        """Удаляет видео дня: пересборка не должна оставлять старые выпуски."""
        self.conn.execute("DELETE FROM videos WHERE day = ?", (day,))
        self.conn.commit()

    def videos_for_day(self, day: str) -> list[sqlite3.Row]:
        return list(self.conn.execute(
            "SELECT * FROM videos WHERE day = ? ORDER BY id", (day,)
        ).fetchall())

    def story_titles(self, within_days: int = 30) -> list[str]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=within_days)).date().isoformat()
        rows = self.conn.execute(
            "SELECT title FROM stories WHERE day >= ?", (cutoff,)
        ).fetchall()
        return [r["title"] for r in rows]

    # ------------------------------------------------------------- выпуски
    def digest_sent_on(self, day: str) -> bool:
        row = self.conn.execute(
            "SELECT status FROM digests WHERE day = ?", (day,)
        ).fetchone()
        return bool(row and row["status"] == "delivered")

    def digest_status(self, day: str) -> str | None:
        row = self.conn.execute("SELECT status FROM digests WHERE day = ?", (day,)).fetchone()
        return row["status"] if row else None

    def save_digest(
        self, day: str, status: str, parts: list[str], model: str,
        input_tokens: int, output_tokens: int,
    ) -> int:
        self.conn.execute(
            """INSERT INTO digests (day, status, parts, chars, model, input_tokens, output_tokens, created_at)
               VALUES (?,?,?,?,?,?,?,?)
               ON CONFLICT(day) DO UPDATE SET status=excluded.status, parts=excluded.parts,
                 chars=excluded.chars, model=excluded.model, input_tokens=excluded.input_tokens,
                 output_tokens=excluded.output_tokens""",
            (day, status, len(parts), sum(len(p) for p in parts), model, input_tokens, output_tokens, _now_iso()),
        )
        self.conn.commit()
        # lastrowid после ON CONFLICT DO UPDATE — это новый, никем не занятый id.
        # Брать его нельзя: части ушли бы в осиротевшую запись, а выпуск
        # остался бы без текста. Читаем настоящий id по дню.
        digest_id = self._digest_id(day)
        # Пересборка может дать меньше частей: без очистки «хвост» старого
        # выпуска остаётся в базе и подмешивается в новый текст.
        self.conn.execute("DELETE FROM digest_parts WHERE digest_id = ?", (digest_id,))
        for i, text in enumerate(parts, start=1):
            self.conn.execute(
                """INSERT INTO digest_parts (digest_id, part_no, total, text, status)
                   VALUES (?,?,?,?, 'pending')""",
                (digest_id, i, len(parts), text),
            )
        self.conn.commit()
        return digest_id

    def _digest_id(self, day: str) -> int:
        row = self.conn.execute("SELECT id FROM digests WHERE day = ?", (day,)).fetchone()
        return int(row["id"]) if row else -1

    def pending_parts(self, day: str) -> list[sqlite3.Row]:
        digest_id = self._digest_id(day)
        return list(self.conn.execute(
            "SELECT * FROM digest_parts WHERE digest_id = ? AND status != 'sent' ORDER BY part_no",
            (digest_id,),
        ).fetchall())

    def mark_part_sent(self, digest_id: int, part_no: int, message_id: str | None) -> None:
        self.conn.execute(
            "UPDATE digest_parts SET status='sent', message_id=? WHERE digest_id=? AND part_no=?",
            (message_id, digest_id, part_no),
        )
        self.conn.commit()

    def mark_digest_delivered(self, day: str) -> None:
        self.conn.execute(
            "UPDATE digests SET status='delivered', delivered_at=? WHERE day=?", (_now_iso(), day)
        )
        self.conn.commit()

    def saved_parts(self, day: str) -> list[str]:
        digest_id = self._digest_id(day)
        rows = self.conn.execute(
            "SELECT text FROM digest_parts WHERE digest_id=? ORDER BY part_no", (digest_id,)
        ).fetchall()
        return [r["text"] for r in rows]

    # -------------------------------------------------------------- прогоны
    def start_run(self, day: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO runs (day, started_at, status) VALUES (?,?,'running')", (day, _now_iso())
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def finish_run(self, run_id: int, status: str, **fields: object) -> None:
        allowed = {"stage", "articles", "stories", "input_tokens", "output_tokens", "error"}
        sets, values = ["finished_at = ?", "status = ?"], [_now_iso(), status]
        for key, value in fields.items():
            if key in allowed:
                sets.append(f"{key} = ?")
                values.append(value)
        values.append(run_id)
        self.conn.execute(f"UPDATE runs SET {', '.join(sets)} WHERE id = ?", values)
        self.conn.commit()

    def spend_today(self, day: str) -> tuple[int, int]:
        row = self.conn.execute(
            "SELECT COALESCE(SUM(input_tokens),0) a, COALESCE(SUM(output_tokens),0) b FROM runs WHERE day=?",
            (day,),
        ).fetchone()
        return int(row["a"]), int(row["b"])

    # ------------------------------------------------------------- settings
    def get_setting(self, key: str, default: str | None = None) -> str | None:
        row = self.conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    def set_setting(self, key: str, value: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO settings(key, value) VALUES (?,?)", (key, value))
        self.conn.commit()
