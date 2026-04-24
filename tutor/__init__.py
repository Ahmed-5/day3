"""On-device AI Math Tutor for early learners (ages 5-9).

Modules:
    curriculum_loader  Load the 60+ item curriculum and diagnostic probes.
    adaptive           BKT + Elo baseline + next-item policy.
    asr_adapt          Whisper-tiny wrapper and number-word normaliser.
    lang_detect        KIN / FR / EN / code-switch detection.
    visual             Scene renderer + blob counter for visual grounding.
    scoring            Correctness scoring and feedback strings.
    storage            Encrypted SQLite progress store.
    dp_sync            Differential-privacy aggregation for upstream sync.
    llm_adapt          Optional LLM feedback generator (off-device by default).
    tts_cache          Local TTS playback with an on-disk cache.
"""

__version__ = "0.1.0"
