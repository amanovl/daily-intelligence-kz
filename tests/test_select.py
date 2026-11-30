from app.pipeline.select import dedupe, is_duplicate, rank
from app.models import Article


def _art(url, title, **kwargs):
    return Article(url=url, title=title, **kwargs)


def test_same_url_deduplicated():
    arts = [_art("https://a.kz/1", "Первая новость"), _art("https://www.a.kz/1/", "Первая новость")]
    assert len(dedupe(arts)) == 1


def test_similar_titles_collapsed():
    arts = [
        _art("https://a.kz/1", "Нацбанк сохранил базовую ставку на уровне 16 процентов"),
        _art("https://b.kz/2", "Нацбанк сохранил базовую ставку на уровне 16 процентов"),
    ]
    assert len(dedupe(arts)) == 1


def test_different_events_not_collapsed():
    arts = [
        _art("https://a.kz/1", "Нацбанк сохранил базовую ставку"),
        _art("https://b.kz/2", "Открытие нового дата-центра в Алматы"),
    ]
    assert len(dedupe(arts)) == 2


def test_is_duplicate_ignores_stopwords():
    assert is_duplicate("И это новость про тенге", "Новость про тенге")


def test_rank_prefers_primary_and_fresh():
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    official = _art("https://nationalbank.kz/x", "Официальный релиз", published_at=now, relevance=1.0)
    weak = _art("https://random.blog/x", "Слух из блога", published_at=now, relevance=0.1)
    ranked = rank([weak, official], min_relevance=0.5, sources={})
    assert ranked[0].url == official.url
