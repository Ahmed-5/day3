"""Language-head adapter.

Runtime policy for this repo is **off-device LLM**:
* We ship templated feedback in ``tutor/scoring.py`` as the default runtime
  path so the on-device footprint stays below 75 MB (a TinyLlama int4 GGUF
  weighs ~600 MB and would bust the budget).
* The QLoRA fine-tune recipe lives in ``scripts/train_qlora.py`` and
  produces a merged int4 GGUF that is **hosted on Hugging Face Hub**.  A
  community-centre facilitator can optionally download it to their laptop
  (not the tablet) to regenerate curriculum variants and feedback scripts
  before each term.

If ``llama-cpp-python`` is installed and an env var ``MTUT_GGUF_PATH``
points at a local GGUF file, this module will route ``generate_feedback``
through the model.  Otherwise it falls through to ``tutor.scoring``.

The runtime path is chosen at import time and logged so Live Defense can
see exactly which path the demo took.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

from tutor.scoring import score as template_score

_log = logging.getLogger(__name__)


def _try_llama_cpp() -> Any | None:
    gguf = os.environ.get("MTUT_GGUF_PATH")
    if not gguf:
        _log.info("llm_adapt: MTUT_GGUF_PATH unset → template feedback")
        return None
    if not Path(gguf).exists():
        _log.warning("llm_adapt: MTUT_GGUF_PATH file missing: %s", gguf)
        return None
    try:
        t0 = time.perf_counter()
        _log.info("llm_adapt: loading llama.cpp GGUF %s", gguf)
        from llama_cpp import Llama  # type: ignore
        model = Llama(
            model_path=gguf, n_ctx=512, n_threads=os.cpu_count() or 2,
            verbose=False,
        )
        _log.info("llm_adapt: llama.cpp ready in %.2fs", time.perf_counter() - t0)
        return model
    except Exception as e:
        _log.warning("llm_adapt: llama.cpp load failed: %s", e, exc_info=_log.isEnabledFor(logging.DEBUG))
        return None


_LLM = _try_llama_cpp()
BACKEND = "llama_cpp" if _LLM is not None else "templates"
_log.info("llm_adapt: BACKEND=%s", BACKEND)


SYSTEM_PROMPT = (
    "You are a patient math tutor for a 5-9 year old child. "
    "Reply in the language the child used (English, French, or Kinyarwanda). "
    "Keep replies under 15 words, encouraging, and never mention you are an AI. "
    "If mixed language, mirror the dominant language and keep the minor-language "
    "number word verbatim."
)


def generate_feedback(item: dict, raw_response: str, *, lang: str = "en",
                      minor_lang: str | None = None) -> dict:
    """Produce feedback text.  Always returns ``{text, lang, backend}``."""
    _log.debug(
        "generate_feedback item=%s lang=%s raw=%r backend=%s",
        item.get("id"), lang, raw_response, "templates" if _LLM is None else "llama_cpp",
    )
    if _LLM is None:
        r = template_score(item, raw_response, lang=lang, minor_lang=minor_lang)
        return {
            "text": r.reply_text,
            "lang": r.reply_lang,
            "correct": r.correct,
            "partial": r.partial,
            "backend": "templates",
        }
    # Chat-style prompt; keep tiny so latency stays < 2.5 s on CPU.
    user = (
        f"Child was asked: {item['stem_en']!r} (correct answer: {item['answer_int']}).\n"
        f"Child said: {raw_response!r} in language={lang} (minor={minor_lang})."
    )
    t0 = time.perf_counter()
    out = _LLM.create_chat_completion(
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": user}],
        max_tokens=60,
        temperature=0.4,
    )
    text = out["choices"][0]["message"]["content"].strip()
    _log.info(
        "llm_adapt: chat_completion done in %.0f ms (chars_out=%s)",
        (time.perf_counter() - t0) * 1000,
        len(text),
    )
    # Still decide correctness via the deterministic scorer (LLMs can lie).
    r = template_score(item, raw_response, lang=lang, minor_lang=minor_lang)
    return {
        "text": text,
        "lang": lang,
        "correct": r.correct,
        "partial": r.partial,
        "backend": "llama_cpp",
    }


__all__ = ["generate_feedback", "BACKEND"]
