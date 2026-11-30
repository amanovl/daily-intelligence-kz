from datetime import datetime, timezone

from app.collectors.news import build_queries, parse_feed


PROFILE = {
    "topic_priorities": [
        {"id": "kazakhstan_world_economy", "priority": 1, "topics": ["экономика Казахстана", "тенге"]},
        {"id": "ai_models_and_industry", "priority": 2, "topics": ["OpenAI", "DeepSeek"]},
    ]
}


def test_build_queries_covers_categories():
    queries = build_queries(PROFILE, 26)
    cats = {c for c, _ in queries}
    assert "kazakhstan_world_economy" in cats
    assert "ai_models_and_industry" in cats


def test_build_queries_always_has_kazakhstan():
    queries = build_queries({"topic_priorities": []}, 26)
    joined = " ".join(q for _, q in queries).lower()
    assert "kazakhstan" in joined or "казахстан" in joined


def test_build_queries_unique():
    queries = build_queries(PROFILE, 26)
    assert len(queries) == len({q.lower() for _, q in queries})


RSS = """<?xml version="1.0"?>
<rss version="2.0"><channel>
<item>
  <title>Новость первая</title>
  <link>https://example.kz/1</link>
  <pubDate>Mon, 30 Nov 2026 09:00:00 +0000</pubDate>
</item>
</channel></rss>"""

ATOM = """<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom">
<entry>
  <title>Atom новость</title>
  <link rel="alternate" href="https://example.kz/atom-1"/>
  <published>2026-11-30T09:00:00Z</published>
</entry>
</feed>"""


def test_parse_rss():
    items = parse_feed(RSS, "https://example.kz/rss")
    assert len(items) == 1
    assert items[0].url == "https://example.kz/1"
    assert items[0].published_at is not None


def test_parse_atom():
    items = parse_feed(ATOM, "https://example.kz/atom")
    assert len(items) == 1
    assert items[0].url == "https://example.kz/atom-1"


def test_parse_broken_feed_returns_empty():
    assert parse_feed("<not xml", "https://example.kz/rss") == []


def test_old_feed_items_dropped():
    old = """<?xml version="1.0"?>
    <rss version="2.0"><channel><item>
    <title>Старое</title><link>https://example.kz/old</link>
    <pubDate>Mon, 01 Jan 2024 09:00:00 +0000</pubDate>
    </item></channel></rss>"""
    assert parse_feed(old, "https://example.kz/rss") == []
