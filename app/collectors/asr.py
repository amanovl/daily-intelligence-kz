"""Транскрибация аудио через faster-whisper.

Нужна для каналов без субтитров (24kz и подобные). На CPU GitHub Actions
модель medium даёт ~x3.9 к реальному времени, то есть 46-минутный выпуск
расшифровывается за ~12 минут. Модель грузится лениво: если субтитры есть,
ASR не запускается вообще.
"""
from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

# Модель по умолчанию: medium — компромисс качества и скорости на CPU.
DEFAULT_MODEL = os.getenv("ASR_MODEL", "medium")
DEFAULT_BEAM = int(os.getenv("ASR_BEAM_SIZE", "1"))
AUDIO_TIMEOUT = 900
MAX_AUDIO_SECONDS = 3600  # длиннее часа не транскрибируем: дорого и обычно стрим

_model = None
_model_name: str | None = None


def reset_model() -> None:
    """Сбрасывает загруженную модель — нужно при переключении на CPU."""
    global _model, _model_name
    _model = None
    _model_name = None


def available() -> bool:
    """Есть ли faster-whisper и yt-dlp."""
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return False
    from app.collectors.youtube import yt_dlp_command

    return yt_dlp_command() is not None


def _add_cuda_dlls() -> None:
    """Добавляет каталоги CUDA-библиотек из пакетов nvidia в PATH (Windows).

    faster-whisper на Windows не находит cublas64_12.dll и cudnn64_9.dll,
    хотя они уже лежат в site-packages. Без этого CUDA тихо падает на CPU.
    """
    if os.name != "nt":
        return
    import site

    candidates: list[Path] = []
    for root in site.getsitepackages() + [site.getusersitepackages()]:
        base = Path(root) / "nvidia"
        if not base.is_dir():
            continue
        for lib in ("cublas", "cudnn", "cuda_nvrtc", "cuda_runtime"):
            bin_dir = base / lib / "bin"
            if bin_dir.is_dir():
                candidates.append(bin_dir)
    if not candidates:
        return
    current = os.environ.get("PATH", "")
    added = [str(p) for p in candidates if str(p) not in current]
    if added:
        os.environ["PATH"] = os.pathsep.join(added + [current])
        log.debug("ASR: в PATH добавлены CUDA-библиотеки: %s", len(added))


def _load_model(name: str, force_cpu: bool = False):
    """Ленивая загрузка модели: одна на процесс."""
    global _model, _model_name
    if _model is not None and _model_name == name:
        return _model
    from faster_whisper import WhisperModel

    device = "cpu" if force_cpu else os.getenv("ASR_DEVICE", "cpu")
    compute = "int8" if device == "cpu" else os.getenv("ASR_COMPUTE_TYPE", "float16")
    threads = int(os.getenv("ASR_CPU_THREADS", "4"))
    if device != "cpu":
        _add_cuda_dlls()
    log.info("ASR: загружаю модель %s (device=%s, %s, потоков %s)", name, device, compute, threads)
    try:
        _model = WhisperModel(name, device=device, compute_type=compute, cpu_threads=threads)
    except Exception as exc:  # noqa: BLE001
        # Нет CUDA-библиотек или драйвера — не теряем выпуск, работаем на CPU
        if device != "cpu":
            log.warning("ASR: не удалось поднять %s (%s) — переключаюсь на CPU", device, exc)
            _model = WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=threads)
        else:
            raise
    _model_name = name
    return _model


def _transcribe(model, audio: Path) -> tuple[list[tuple[int, str]], object]:
    """Прогоняет модель и собирает сегменты с отметками времени.

    Язык не задаём: 24kz чередует русские и казахские выпуски, а жёсткий
    language="ru" на казахском даёт мусор. После распознавания проверяем,
    что язык русский — иначе видео отбрасывается вызывающим кодом.
    """
    segments_iter, info = model.transcribe(
        str(audio), beam_size=DEFAULT_BEAM,
        vad_filter=True, condition_on_previous_text=False,
    )
    segments: list[tuple[int, str]] = []
    for seg in segments_iter:
        text = seg.text.strip()
        if text:
            segments.append((int(seg.start * 1000), text))
    return segments, info


def download_audio(url: str, workdir: Path) -> Path | None:
    """Скачивает только аудиодорожку в m4a — быстрее и легче видео."""
    from app.collectors.youtube import yt_dlp_command

    cmd = yt_dlp_command()
    if not cmd:
        log.warning("ASR: yt-dlp не найден")
        return None
    target = workdir / "audio.m4a"
    try:
        result = subprocess.run(
            [*cmd, "-f", "bestaudio[ext=m4a]/bestaudio", "--no-warnings",
             "-o", str(target), url],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=AUDIO_TIMEOUT,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        log.warning("ASR: аудио не скачано (%s)", exc)
        return None
    if not target.exists():
        log.warning("ASR: yt-dlp не создал файл: %s", (result.stderr or "")[-200:])
        return None
    return target


@dataclass
class AsrResult:
    segments: list[tuple[int, str]]
    language: str
    duration: float

    @property
    def chars(self) -> int:
        return sum(len(t) for _, t in self.segments)


def transcribe_url(url: str, duration_hint: int = 0, model_name: str | None = None) -> AsrResult | None:
    """Скачивает аудио и расшифровывает. Возвращает None при любой проблеме."""
    if duration_hint and duration_hint > MAX_AUDIO_SECONDS:
        log.info("ASR: видео %s c длиннее часа — пропускаю", url)
        return None
    if not available():
        log.warning("ASR: faster-whisper или yt-dlp недоступны")
        return None

    name = model_name or DEFAULT_MODEL
    with tempfile.TemporaryDirectory(prefix="dikz_asr_") as tmp:
        audio = download_audio(url, Path(tmp))
        if audio is None:
            return None
        size_mb = audio.stat().st_size / 1e6
        log.info("ASR: аудио %.1f МБ, расшифровываю моделью %s", size_mb, name)
        try:
            model = _load_model(name)
            segments, info = _transcribe(model, audio)
        except Exception as exc:  # noqa: BLE001
            # Сбой возможен и при загрузке, и во время работы (нет CUDA-библиотек).
            # Тогда честно повторяем на CPU, а не теряем видео.
            if os.getenv("ASR_DEVICE", "cpu") != "cpu":
                log.warning("ASR: сбой на %s (%s) — повтор на CPU",
                            os.getenv("ASR_DEVICE"), exc)
                try:
                    reset_model()
                    model = _load_model(name, force_cpu=True)
                    segments, info = _transcribe(model, audio)
                except Exception as exc2:  # noqa: BLE001
                    log.warning("ASR: расшифровка не удалась и на CPU (%s)", exc2)
                    return None
            else:
                log.warning("ASR: расшифровка не удалась (%s)", exc)
                return None
    log.info("ASR: готово, фрагментов %s, символов %s, длительность %.0f c, язык %s",
             len(segments), sum(len(t) for _, t in segments), info.duration,
             getattr(info, "language", "?"))
    return AsrResult(segments=segments, language=info.language, duration=info.duration)
