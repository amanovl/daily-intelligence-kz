from app.telegram_format import TELEGRAM_SAFE, chunk_for_telegram


def test_short_text_single_part():
    parts = chunk_for_telegram("Привет, это выпуск.")
    assert parts == ["Привет, это выпуск."]


def test_empty_text():
    assert chunk_for_telegram("") == []
    assert chunk_for_telegram("   \n\n  ") == []


def test_every_part_under_telegram_limit():
    text = "\n\n".join(f"Абзац {i}. " + "Слово " * 200 for i in range(20))
    parts = chunk_for_telegram(text)
    assert len(parts) > 1
    for part in parts:
        assert len(part) <= 4096


def test_parts_are_labelled_in_order():
    text = "\n\n".join("Текст " * 120 for _ in range(10))
    parts = chunk_for_telegram(text)
    total = len(parts)
    for idx, part in enumerate(parts, start=1):
        assert part.startswith(f"Часть {idx} из {total}")


def test_url_is_not_broken():
    url = "https://example.com/very/long/article?param=1&other=2"
    text = ("Вступление. " * 200) + f"\n\nСсылка: {url}\n\n" + ("Продолжение. " * 200)
    parts = chunk_for_telegram(text)
    assert any(url in p for p in parts)
    for p in parts:
        assert "https://example.com/very/lo" in p or url not in p


def test_huge_paragraph_without_breaks():
    text = "слово " * 5000
    parts = chunk_for_telegram(text)
    assert all(len(p) <= 4096 for p in parts)
    assert len(parts) > 1


def test_chunk_target_from_profile_respected():
    text = "\n\n".join("Абзац номер. " * 100 for _ in range(30))
    parts = chunk_for_telegram(text, limit=1200)
    for part in parts:
        assert len(part) <= 1200 + 60
