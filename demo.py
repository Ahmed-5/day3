"""Gradio child-facing demo for the on-device math tutor.

Run::

    python demo.py                # auto-pick a free port
    python demo.py --tap-only     # disable mic even if ASR is installed

The UI:
* big visual of the current item (rendered by ``tutor.visual``),
* a microphone button (voice input) AND a keypad (tap fallback),
* feedback shown in the child's detected language,
* silence fallback: after 10 s with no response, the stem is repeated in
  a simpler form.

The first-90-seconds flow for a brand-new learner:
    0 s  — warm welcome in Kinyarwanda (low-risk greeting).
    6 s  — first task: tap the biggest number (2 vs 5) — no speech needed.
   16 s  — positive feedback regardless of correctness; repeat with new items.
   60 s  — first voice prompt invited ("say the number you see").
   90 s  — graduate to the BKT-selected item.

Silence handling:
    If the child stays silent for 10 s, the tutor says (in the learner's
    language): "It's okay. Let's count together." and repeats the item with
    the visual highlighted.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

# Offline-mode for Gradio to avoid any accidental calls when the tablet
# has no internet (the brief requires no external API calls).
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "false")

from tutor.logutil import configure_logging

log = configure_logging("math_tutor.demo")

import gradio as gr

from tutor.adaptive import BKT, Policy
from tutor.curriculum_loader import load as load_curriculum, SKILLS, localized_stem
from tutor.lang_detect import detect as detect_lang, dominant_and_minor
from tutor.llm_adapt import generate_feedback, BACKEND as LLM_BACKEND
from tutor.scoring import parse_answer
from tutor.visual import render_scene
from tutor.asr_adapt import load_asr

log.info(
    "demo: tutor stack loaded (LLM backend=%s, MTUT_LOG_LEVEL=%s)",
    LLM_BACKEND,
    os.environ.get("MTUT_LOG_LEVEL", "INFO"),
)


# ---------------------------------------------------------------------------
# Audio helpers (Gradio versions differ; Windows mic can return filepath or ndarray)
# ---------------------------------------------------------------------------
def _audio_to_path(audio) -> str | None:
    """Return a readable audio path, or None if nothing was recorded."""
    if audio is None:
        log.debug("audio: None (no recording)")
        return None
    if isinstance(audio, str) and audio.strip():
        log.debug("audio: filepath %s", audio)
        return audio
    # Gradio may pass (sample_rate, numpy_array) for some component configs.
    if isinstance(audio, (list, tuple)) and len(audio) == 2:
        sr, data = audio[0], audio[1]
        try:
            import tempfile

            import numpy as np
            import soundfile as sf

            arr = np.asarray(data, dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            fd, path = tempfile.mkstemp(suffix=".wav")
            import os as _os
            _os.close(fd)
            sf.write(path, arr, int(sr))
            log.debug("audio: wrote temp wav sr=%s samples=%s path=%s", sr, arr.shape[0], path)
            return path
        except Exception as e:
            log.warning("audio: numpy→wav failed: %s", e)
            return None
    log.debug("audio: unhandled type %s", type(audio))
    return None


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class TutorSession:
    def __init__(self, language: str = "kin", tap_only: bool = False):
        self.language = language
        self.tap_only = tap_only
        self.items = load_curriculum()
        self.bkt = BKT(SKILLS)
        self.policy = Policy(target=0.75)
        self.recent: list[str] = []
        self.current = self._next_item()
        self.asr = load_asr() if not tap_only else None
        self.t_presented = time.time()
        self.metrics = {"items": 0, "correct": 0, "lat_ms_sum": 0.0}
        log.info(
            "session start: items=%s tap_only=%s asr=%s",
            len(self.items), tap_only, getattr(self.asr, "backend", None),
        )

    def _next_item(self):
        nxt = self.policy.choose(self.bkt, self.items, recent_ids=self.recent[-5:])
        self.recent.append(nxt["id"])
        self.t_presented = time.time()
        return nxt

    def present(self):
        it = self.current
        # Visual: render_scene for counting items; otherwise a simple numeric card
        img = None
        shape = it.get("visual", "")
        if it["skill"] == "counting" and "_" in shape:
            parts = shape.split("_")
            try:
                n = int(parts[-1]); s = "_".join(parts[:-1])
                img = render_scene(n, s)
            except ValueError:
                img = render_scene(int(it["answer_int"]), parts[0])
        stem = localized_stem(it, self.language)
        return img, stem, f"Skill: {it['skill']} · difficulty {it['difficulty']}"

    def submit(self, tap_answer: str, audio_path: str | None):
        t0 = time.time()
        raw = tap_answer.strip()
        asr_note = ""
        if not raw and audio_path and self.asr is None:
            asr_note = " · mic audio ignored (enable ASR or turn off tap-only)"
        # Mic takes precedence if we have ASR and no tap text.
        elif not raw and audio_path and self.asr is not None:
            # Pitch-shift hurts fr/en recognition; use only for KIN child-voice tilt.
            pshift = 4.0 if self.language == "kin" else 0.0
            log.info(
                "submit: ASR path=%s ui_lang=%s pitch_shift=%s",
                audio_path, self.language, pshift,
            )
            tr = self.asr.transcribe(
                audio_path, language=self.language, pitch_shift_semitones=pshift,
            )
            raw = tr.text.strip()
            log.info("submit: ASR result lang=%s text=%r", tr.language, raw)
            if not raw and getattr(self.asr, "backend", "") == "tap_fallback":
                asr_note = (
                    " · voice skipped (install ASR: "
                    "`pip install faster-whisper soundfile` — see README)"
                )
            elif not raw:
                asr_note = " · voice heard but transcription empty (try again / check mic level)"
        lang = detect_lang(raw) if raw else self.language
        dom, minor = dominant_and_minor(raw) if raw else (self.language, None)
        effective_lang = dom if dom != "unknown" else self.language
        fb = generate_feedback(self.current, raw,
                               lang=effective_lang, minor_lang=minor)
        self.bkt.update(self.current, fb["correct"])
        self.metrics["items"] += 1
        self.metrics["correct"] += int(fb["correct"])
        latency_ms = (time.time() - t0) * 1000
        self.metrics["lat_ms_sum"] += latency_ms
        self.current = self._next_item()
        status = (f"lang={effective_lang} · backend={fb['backend']}/"
                  f"{LLM_BACKEND} · asr={getattr(self.asr, 'backend', 'none')}"
                  f"{asr_note} · latency={latency_ms:.0f} ms · "
                  f"mastery={self._mastery_str()}")
        return fb["text"], status

    def _mastery_str(self) -> str:
        return " ".join(f"{s[:3]}={v:.2f}" for s, v in self.bkt.mastery().items())

    def silence_fallback(self):
        """Called by the 10-second watchdog if the child stays silent."""
        it = self.current
        stem = localized_stem(it, self.language)
        if self.language == "kin":
            return f"Nibibiri. Reka dubare hamwe. {stem}"
        if self.language == "fr":
            return f"Ça va. Comptons ensemble. {stem}"
        return f"It's okay. Let's count together. {stem}"


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------
def _asr_banner(asr) -> str:
    if asr is None:
        return "**Voice:** off (tap-only mode). Uncheck *Tap-only* after installing ASR (below) to use the mic."
    b = getattr(asr, "backend", "none")
    if b == "tap_fallback":
        return (
            "**Voice:** tap-only fallback (no speech model). "
            "Install **`pip install faster-whisper soundfile`** and restart "
            "the demo to enable the microphone."
        )
    return f"**Voice:** `{b}` — record, then Submit (works offline)."


def build_ui(tap_only: bool = False):
    session = TutorSession(language="kin", tap_only=tap_only)

    with gr.Blocks(title="AI Math Tutor — Early Learners") as demo:
        gr.Markdown("## Urakaze! Welcome! Bienvenue!\n"
                    "Tap a number or say the answer.")
        asr_banner = gr.Markdown(_asr_banner(session.asr))
        with gr.Row():
            lang = gr.Radio(["kin", "en", "fr"], value="kin", label="Language")
            tap_only_box = gr.Checkbox(value=tap_only, label="Tap-only mode")
        with gr.Row():
            img_out = gr.Image(type="pil", label="Look at the picture", height=260)
            stem_out = gr.Textbox(label="Question", interactive=False, lines=2)
        skill_out = gr.Markdown()
        with gr.Row():
            mic = gr.Audio(sources=["microphone"], type="filepath",
                           label="Say the answer", visible=not tap_only)
            tap = gr.Textbox(label="Or type a number", value="")
        with gr.Row():
            go = gr.Button("Submit", variant="primary")
            skip = gr.Button("Skip")
            silent = gr.Button("I don't know (10 s silent)")
        feedback_out = gr.Textbox(label="Tutor says", interactive=False, lines=2)
        status_out = gr.Markdown()

        def _on_lang(l):
            session.language = l
            i, s, k = session.present()
            return i, s, k

        def _on_tap_only(flag):
            session.tap_only = bool(flag)
            session.asr = None if flag else load_asr()
            return gr.update(visible=not flag), _asr_banner(session.asr)

        def _present():
            i, s, k = session.present()
            return i, s, k

        def _submit(tap_text, audio):
            path = _audio_to_path(audio)
            fb, status = session.submit(tap_text, path)
            i, s, k = session.present()
            return i, s, k, fb, status, "", None

        def _skip():
            session.current = session._next_item()
            i, s, k = session.present()
            return i, s, k, "", ""

        def _silent():
            msg = session.silence_fallback()
            return msg

        def _load():
            i, s, k = session.present()
            return i, s, k, _asr_banner(session.asr)

        demo.load(_load, outputs=[img_out, stem_out, skill_out, asr_banner])
        lang.change(_on_lang, inputs=[lang], outputs=[img_out, stem_out, skill_out])
        tap_only_box.change(_on_tap_only, inputs=[tap_only_box], outputs=[mic, asr_banner])
        go.click(_submit, inputs=[tap, mic],
                 outputs=[img_out, stem_out, skill_out, feedback_out, status_out, tap, mic])
        skip.click(_skip, outputs=[img_out, stem_out, skill_out, feedback_out, status_out])
        silent.click(_silent, outputs=[feedback_out])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tap-only", action="store_true",
                    help="Disable microphone input (fallback for no-ASR rollouts).")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--no-launch", action="store_true",
                    help="Build the UI but do not call .launch() (smoke test).")
    args = ap.parse_args()
    log.info(
        "demo launch tap_only=%s port=%s no_launch=%s",
        args.tap_only, args.port, args.no_launch,
    )
    demo = build_ui(tap_only=args.tap_only)
    if not args.no_launch:
        log.info("starting Gradio server (share=False)")
        demo.launch(server_port=args.port or None, inbrowser=False, share=False)
    else:
        print("demo.py: UI built (--no-launch), skipping network listen.")
