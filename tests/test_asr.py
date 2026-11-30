from pathlib import Path
from unittest import mock

import pytest

from app.collectors import asr, youtube
from app.collectors.asr import AsrResult


def test_available_false_without_faster_whisper(monkeypatch):
    original_import = __builtins__["__import__"]

    def fake_import(name, *args, **kwargs):
        if name == "faster_whisper":
            raise ImportError("нет")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", fake_import)
    assert asr.available() is False


def test_available_checks_yt_dlp(monkeypatch):
    monkeypatch.setattr(youtube, "yt_dlp_command", lambda: None)
    assert asr.available() is False


def test_yt_dlp_command_prefers_module(monkeypatch):
    cmd = youtube.yt_dlp_command()
    # В окружении с установленным пакетом запуск идёт через текущий интерпретатор
    assert cmd is not None
    if cmd[0].endswith("python") or cmd[0].endswith("python.exe"):
        assert cmd[1:] == ["-m", "yt_dlp"]


def test_download_audio_without_ytdlp(monkeypatch, tmp_path):
    monkeypatch.setattr(youtube, "yt_dlp_command", lambda: None)
    assert asr.download_audio("https://youtu.be/x", tmp_path) is None


def test_download_audio_failure_returns_none(monkeypatch, tmp_path):
    monkeypatch.setattr(youtube, "yt_dlp_command", lambda: ["yt-dlp"])

    class FakeResult:
        returncode = 1
        stderr = "ERROR: 403 Forbidden"
        stdout = ""

    monkeypatch.setattr(asr.subprocess, "run", lambda *a, **k: FakeResult())
    assert asr.download_audio("https://youtu.be/x", tmp_path) is None


def test_transcribe_rejects_too_long(monkeypatch):
    called = []
    monkeypatch.setattr(asr, "available", lambda: called.append(1) or True)
    result = asr.transcribe_url("https://youtu.be/x", duration_hint=5000)
    assert result is None
    assert not called  # до проверки инструментов дело не дошло


def test_transcribe_without_asr_tools(monkeypatch):
    monkeypatch.setattr(asr, "available", lambda: False)
    assert asr.transcribe_url("https://youtu.be/x", duration_hint=600) is None


def test_asr_result_chars():
    r = AsrResult(segments=[(0, "привет"), (1000, "мир")], language="ru", duration=2.0)
    assert r.chars == 9  # 6 + 3


def test_fetch_transcript_with_asr_skips_when_subtitles_exist(monkeypatch):
    video = youtube.Video(video_id="abc", title="t", channel="c", duration=600,
                          url="https://youtu.be/abc")
    monkeypatch.setattr(youtube, "fetch_transcript", lambda v, **k: [(0, "субтитры")])
    monkeypatch.setattr(asr, "transcribe_url", lambda *a, **k: pytest.fail("ASR не должен вызываться"))

    segs = youtube.fetch_transcript_with_asr(video)
    assert segs == [(0, "субтитры")]
    assert video.transcript_source == ""  # выставит обычная ветка


def test_fetch_transcript_with_asr_falls_back(monkeypatch):
    video = youtube.Video(video_id="abc", title="t", channel="c", duration=600,
                          url="https://youtu.be/abc")
    monkeypatch.setattr(youtube, "fetch_transcript", lambda v, **k: [])
    monkeypatch.setattr(asr, "available", lambda: True)
    monkeypatch.setattr(asr, "transcribe_url",
                        lambda *a, **k: AsrResult(segments=[(0, "расшифровка")],
                                                  language="ru", duration=600.0))

    segs = youtube.fetch_transcript_with_asr(video)
    assert segs == [(0, "расшифровка")]
    assert video.transcript == [(0, "расшифровка")]
    assert video.transcript_source == "asr"


def test_fetch_transcript_with_asr_respects_disable(monkeypatch):
    video = youtube.Video(video_id="abc", title="t", channel="c", duration=600,
                          url="https://youtu.be/abc")
    monkeypatch.setattr(youtube, "fetch_transcript", lambda v, **k: [])
    assert youtube.fetch_transcript_with_asr(video, use_asr=False) == []


def test_fetch_transcript_with_asr_when_asr_unavailable(monkeypatch):
    video = youtube.Video(video_id="abc", title="t", channel="c", duration=600,
                          url="https://youtu.be/abc")
    monkeypatch.setattr(youtube, "fetch_transcript", lambda v, **k: [])
    monkeypatch.setattr(asr, "available", lambda: False)
    assert youtube.fetch_transcript_with_asr(video) == []
