"""Подготовка выпуска к Telegram: plain text, разбиение по 4096 символов."""
from __future__ import annotations

import re

TELEGRAM_SAFE = 3800
TELEGRAM_HARD_LIMIT = 4096
PART_LABEL = "Часть {n} из {total}"


def chunk_for_telegram(text: str, limit: int = TELEGRAM_SAFE) -> list[str]:
    """Делит текст на части по абзацам, не разрывая URL и абзацы."""
    limit = max(600, min(limit, TELEGRAM_HARD_LIMIT - 60))
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []

    blocks = [b.strip("\n") for b in re.split(r"\n{2,}", text) if b.strip()]
    parts: list[str] = []
    current = ""

    for block in blocks:
        if len(block) > limit:
            if current:
                parts.append(current.strip())
                current = ""
            parts.extend(_split_long(block, limit))
            continue
        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) <= limit:
            current = candidate
        else:
            parts.append(current.strip())
            current = block

    if current.strip():
        parts.append(current.strip())

    if not parts:
        return []
    if len(parts) == 1:
        return parts
    total = len(parts)
    labelled = []
    for idx, part in enumerate(parts, start=1):
        label = PART_LABEL.format(n=idx, total=total)
        labelled.append(f"{label}\n\n{part}")
    return labelled


def _split_long(block: str, limit: int) -> list[str]:
    """Делит очень длинный абзац по предложениям, затем по словам."""
    pieces: list[str] = []
    sentences = re.split(r"(?<=[.!?])\s+", block)
    current = ""
    for sentence in sentences:
        if len(sentence) > limit:
            if current:
                pieces.append(current.strip())
                current = ""
            pieces.extend(_split_words(sentence, limit))
            continue
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= limit:
            current = candidate
        else:
            pieces.append(current.strip())
            current = sentence
    if current:
        pieces.append(current.strip())
    return pieces


def _split_words(text: str, limit: int) -> list[str]:
    words = text.split(" ")
    pieces, current = [], ""
    for word in words:
        if len(word) > limit:
            if current:
                pieces.append(current.strip())
                current = ""
            pieces.extend(word[i : i + limit] for i in range(0, len(word), limit))
            continue
        candidate = f"{current} {word}".strip() if current else word
        if len(candidate) <= limit:
            current = candidate
        else:
            pieces.append(current.strip())
            current = word
    if current:
        pieces.append(current.strip())
    return pieces
