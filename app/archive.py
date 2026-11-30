"""Импорт архива прошлых выпусков и извлечение редакционного профиля."""
from __future__ import annotations

import json
import logging
from pathlib import Path

from app.deepseek import DeepSeekClient, extract_json

log = logging.getLogger(__name__)

ARCHIVE_PROMPT = """Ниже фрагменты прошлых ежедневных выпусков. Извлеки редакционные выводы:
глубину объяснений, типичную структуру, повторы тем, удачные приёмы изложения.
Не пересказывай новости как актуальные. Не выдумывай то, чего нет в тексте.
Ответ строго JSON: {{"style_notes": "...", "structure": ["..."], "recurring_topics": ["..."],
"good_examples": ["..."]}}

Тексты:
{texts}
"""


def ingest_archive(archive_dir: Path, client: DeepSeekClient, out_path: Path) -> dict:
    files = [p for p in archive_dir.glob("*") if p.suffix.lower() in {".md", ".txt", ".json"} and p.name.lower() != "readme.md"]
    if not files:
        log.info("Архив пуст: нет файлов для импорта в %s", archive_dir)
        return {"imported": 0, "notes": "Архив пуст — стиль архива не использовался."}

    texts = []
    for path in files:
        raw = path.read_text(encoding="utf-8", errors="replace")
        if path.suffix.lower() == ".json":
            try:
                raw = json.dumps(json.loads(raw), ensure_ascii=False)[:12000]
            except json.JSONDecodeError:
                pass
        texts.append(f"### {path.name}\n{raw[:12000]}")

    joined = "\n\n".join(texts)[:80000]
    result = client.chat(
        [{"role": "user", "content": ARCHIVE_PROMPT.format(texts=joined)}],
        thinking=True,
        json_mode=True,
    )
    data = extract_json(result.text)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "# Редакционный профиль из архива\n\n"
        f"Источников проанализировано: {len(files)}\n\n"
        f"## Стиль\n{data.get('style_notes', '')}\n\n"
        "## Структура\n" + "\n".join(f"- {s}" for s in data.get("structure", [])) + "\n\n"
        "## Повторяющиеся темы\n" + "\n".join(f"- {s}" for s in data.get("recurring_topics", [])) + "\n\n"
        "## Примеры\n" + "\n".join(f"- {s}" for s in data.get("good_examples", [])) + "\n",
        encoding="utf-8",
    )
    log.info("Проанализировано %s архивных файлов", len(files))
    return {"imported": len(files), "profile_path": str(out_path)}
