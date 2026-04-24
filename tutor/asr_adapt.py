"""ASR adapter with an offline, dependency-light fallback.

Hierarchy of transcribers, in order of preference:

1. **faster-whisper** (OpenAI Whisper via CTranslate2) — default model
   **``small``** for usable French; ``tiny`` is fast but **weak on French**.
2. **Tap-only fallback** — returns ``""`` so the UI can rely on the keypad.

Environment (optional):

* ``MTUT_WHISPER_SIZE`` — ``tiny`` / ``base`` / ``small`` (default) / ``medium`` / …
  passed to ``WhisperModel``. Use at least **small** for French children.
* ``MTUT_WHISPER_BEAM`` — beam size (default **1** for ``tiny``, **5** for larger models).
* ``MTUT_ASR_VAD`` — ``1`` to enable VAD (default ``0``).
* ``MTUT_LOG_LEVEL`` — ``DEBUG`` for ASR traces.

Child-voice pitch shift is applied only for **Kinyarwanda** in the demo;
French/English stay unshifted.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

NUMBER_WORD_NORMALISE = {
    "tu": "two", "tree": "three", "tri": "three",
    "fo": "four", "fi": "five", "siks": "six",
    "sev": "seven", "ete": "eight", "et": "eight",
    "naine": "nine", "tweny": "twenty", "twewenti": "twenty",
    "esheshatu": "six", "eshanu": "five", "eshatu": "three",
}

# Hints for short math answers (rich French lexicon steers Whisper toward digits)
_INITIAL_PROMPT = {
    "fr": (
        "Réponse courte en français : un nombre. "
        "Mots : un deux trois quatre cinq six sept huit neuf dix, "
        "onze douze treize quatorze quinze seize dix-sept dix-huit dix-neuf vingt."
    ),
    "en": "Very short answer: a digit or English number word like five, three.",
}


@dataclass
class TranscriptionResult:
    text: str
    language: str  # "en" | "fr" | "kin" | "unknown"
    confidence: float
    backend: str


def normalise_number_words(text: str) -> str:
    if not text:
        return text
    toks = text.lower().split()
    return " ".join(NUMBER_WORD_NORMALISE.get(t, t) for t in toks)


class TapFallbackASR:
    """Used when no real ASR is installed — surfaces tap-only mode upstream."""
    backend = "tap_fallback"

    def transcribe(self, audio_path: str | Path, *, language: str | None = None,
                   pitch_shift_semitones: float = 0.0) -> TranscriptionResult:
        log.debug("tap_fallback.transcribe path=%s ui_lang=%s", audio_path, language)
        return TranscriptionResult(
            text="",
            language=language or "unknown",
            confidence=0.0,
            backend=self.backend,
        )


def whisper_model_size() -> str:
    """Larger models = much better French. Default ``small`` (~500 MB cache)."""
    raw = (os.environ.get("MTUT_WHISPER_SIZE") or "small").strip().lower()
    return raw if raw else "small"


def whisper_beam_size(model_size: str) -> int:
    if os.environ.get("MTUT_WHISPER_BEAM"):
        try:
            return max(1, int(os.environ["MTUT_WHISPER_BEAM"]))
        except ValueError:
            pass
    return 1 if model_size in ("tiny", "tiny.en") else 5


def _try_faster_whisper(model_size: str) -> Any | None:
    try:
        from faster_whisper import WhisperModel  # type: ignore

        return WhisperModel(model_size, device="cpu", compute_type="int8")
    except Exception as e:
        log.warning("faster-whisper import/load failed: %s", e, exc_info=log.isEnabledFor(logging.DEBUG))
        return None


def _pitch_shift(audio_path: str | Path, semitones: float) -> str | Path:
    if semitones == 0:
        return audio_path
    try:
        import tempfile

        import librosa
        import soundfile as sf

        y, sr = sf.read(str(audio_path))
        if y.ndim > 1:
            y = y.mean(axis=1)
        y2 = librosa.effects.pitch_shift(y=y, sr=sr, n_steps=semitones)
        fd, out = tempfile.mkstemp(suffix=".wav")
        import os as _os
        _os.close(fd)
        out = Path(out)
        sf.write(str(out), y2, sr)
        log.debug("pitch_shift wrote %s (n_steps=%s)", out, semitones)
        return out
    except Exception as e:
        log.warning("pitch_shift failed, using raw audio: %s", e)
        return audio_path


def _audio_meta(path: str | Path) -> str:
    try:
        import soundfile as sf

        info = sf.info(str(path))
        return f"duration_s={info.duration:.3f} sr={info.samplerate} frames={info.frames}"
    except Exception as e:
        return f"meta_unavailable ({e})"


def _ui_to_whisper_lang(language: str | None) -> str | None:
    """Whisper expects ISO-639-1; Kinyarwanda uses auto-detect."""
    if language in ("en", "fr"):
        return language
    return None


class FasterWhisperASR:
    def __init__(self, model_size: str | None = None):
        self.model_size = model_size or whisper_model_size()
        self.beam_size = whisper_beam_size(self.model_size)
        self.backend = f"faster-whisper-{self.model_size}-int8"
        t0 = time.perf_counter()
        log.info(
            "ASR loading faster-whisper model=%s device=cpu compute=int8 beam=%s",
            self.model_size,
            self.beam_size,
        )
        self.model = _try_faster_whisper(self.model_size)
        if self.model is None:
            raise RuntimeError("faster-whisper is not installed")
        log.info("ASR model ready in %.2fs (%s)", time.perf_counter() - t0, self.backend)

    def transcribe(self, audio_path: str | Path, *, language: str | None = None,
                   pitch_shift_semitones: float = 0.0) -> TranscriptionResult:
        path = Path(audio_path)
        if not path.is_file():
            log.warning("ASR transcribe: missing file %s", path)
            return TranscriptionResult(
                text="", language=language or "unknown", confidence=0.0,
                backend=self.backend,
            )

        sz = path.stat().st_size
        meta = _audio_meta(path)
        ui_lang = language
        fw_lang = _ui_to_whisper_lang(language)
        vad = os.environ.get("MTUT_ASR_VAD", "0").strip() == "1"
        log.info(
            "ASR transcribe start path=%s bytes=%s %s ui_lang=%s whisper_lang=%s vad=%s pitch=%s",
            path, sz, meta, ui_lang, fw_lang, vad, pitch_shift_semitones,
        )

        src = _pitch_shift(audio_path, pitch_shift_semitones)
        t0 = time.perf_counter()

        def _run(whisper_lang: str | None, prompt: str | None) -> tuple[Any, Any]:
            kwargs: dict[str, Any] = {
                "beam_size": self.beam_size,
                "vad_filter": vad,
                "without_timestamps": True,
                "condition_on_previous_text": False,
            }
            if whisper_lang is not None:
                kwargs["language"] = whisper_lang
            if prompt:
                kwargs["initial_prompt"] = prompt
            try:
                return self.model.transcribe(str(src), **kwargs)
            except TypeError:
                for k in ("initial_prompt", "without_timestamps", "condition_on_previous_text"):
                    kwargs.pop(k, None)
                return self.model.transcribe(str(src), **kwargs)

        prompt = _INITIAL_PROMPT.get(language or "", "") or None
        segments, info = _run(fw_lang, prompt if fw_lang else None)
        parts = [seg.text for seg in segments]
        text = " ".join(parts).strip()
        log.debug("ASR first pass segments=%s raw=%r info=%s", len(parts), text, info)

        # Forced fr/en can fail on noisy browser mics; retry with auto-detect.
        if not text and fw_lang in ("fr", "en"):
            log.info("ASR empty with forced %s — retry with auto language", fw_lang)
            segments, info = _run(None, None)
            parts = [seg.text for seg in segments]
            text = " ".join(parts).strip()
            log.debug("ASR retry segments=%s raw=%r", len(parts), text)

        lang_guess = getattr(info, "language", None) or fw_lang or language or "unknown"
        if lang_guess == "en" or fw_lang == "en":
            text = normalise_number_words(text)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        conf = float(getattr(info, "language_probability", None) or 0.0)
        log.info(
            "ASR transcribe done in %.0f ms lang=%s conf=%.3f text=%r",
            elapsed_ms, lang_guess, conf, text[:200] + ("…" if len(text) > 200 else ""),
        )
        return TranscriptionResult(
            text=text, language=lang_guess, confidence=conf, backend=self.backend,
        )


def load_asr(prefer: str = "faster-whisper") -> Any:
    """Return whichever ASR is available. Never raises."""
    if prefer == "faster-whisper":
        try:
            return FasterWhisperASR()
        except Exception as e:
            log.warning("ASR load_asr: falling back to tap (faster-whisper failed): %s", e)
    else:
        log.info("ASR load_asr: prefer=%s → tap_fallback", prefer)
    return TapFallbackASR()


__all__ = [
    "TranscriptionResult", "TapFallbackASR", "FasterWhisperASR",
    "load_asr", "normalise_number_words",
]
