"""End-to-end smoke test — runs on a free Colab CPU in < 30 s.

Covers:
    * curriculum has >= 60 items
    * BKT + Elo both predict_correct() without NaNs
    * visual grounding self-test reaches >= 80% on a tiny battery
    * lang_detect labels 9/10 fixtures correctly
    * storage.EncryptedLearnerStore round-trips through passphrase
    * dp_sync.aggregate honours the ε budget shape
    * scoring.score returns feedback in the child's language
    * demo.py builds its Gradio UI without launching a server

Run::

    python -m pytest -q tests/
"""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import pytest


def test_curriculum_has_60_items():
    from tutor.curriculum_loader import load, SKILLS, skill_stats
    items = load()
    assert len(items) >= 60, f"only {len(items)} items"
    stats = skill_stats()
    for s in SKILLS:
        assert stats[s] >= 6, f"skill {s} under-represented: {stats[s]}"


def test_bkt_and_elo_update_without_nan():
    import math
    from tutor.adaptive import BKT, Elo
    from tutor.curriculum_loader import by_id, SKILLS
    bkt = BKT(SKILLS); elo = Elo()
    for item_id, correct in [("A001", True), ("A001", False), ("A002", True)] * 5:
        it = by_id(item_id)
        for m in (bkt, elo):
            p = m.predict_correct(it)
            assert 0.0 <= p <= 1.0 and not math.isnan(p)
            m.update(it, correct)
    for v in bkt.mastery().values():
        assert 0.0 <= v <= 1.0


def test_visual_self_test():
    from tutor.visual import _self_test
    acc = _self_test(verbose=False)
    assert acc >= 0.8, f"visual grounding accuracy fell to {acc:.2%}"


def test_curriculum_has_all_stem_languages():
    from tutor.curriculum_loader import load
    for it in load():
        for key in ("stem_en", "stem_fr", "stem_kin"):
            assert str(it.get(key, "")).strip(), f"{it['id']} missing {key}"


def test_lang_detect_fixtures():
    from tutor.lang_detect import detect, dominant_and_minor
    cases = [
        ("five", "en"), ("cinq", "fr"), ("gatanu", "kin"),
        ("it's gatanu", "mix"), ("cinq apples", "mix"),
        ("", "unknown"),
    ]
    hits = sum(1 for t, e in cases if detect(t) == e)
    assert hits >= len(cases) - 1, f"lang_detect hits={hits}/{len(cases)}"
    # Digits-only: no lexical signal — must not default to kin (demo UI lang).
    assert dominant_and_minor("5")[0] == "unknown"
    assert dominant_and_minor("12")[0] == "unknown"


def test_encrypted_store_roundtrip():
    from tutor.storage import EncryptedLearnerStore, LearnerState, BadPassphraseError
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "s.db.enc"
        store = EncryptedLearnerStore(path, "pin1234")
        with store.session() as s:
            s.upsert_learner(LearnerState(
                learner_id="L001", display_name="Kid",
                mastery={"counting": 0.5},
                sessions=1, last_seen_ts=time.time(),
            ))
            s.log_event("L001", "A001", "addition", True, "2", "en")
        # Re-open and read back
        s2 = EncryptedLearnerStore(path, "pin1234")
        with s2.session() as s:
            got = s.get_learner("L001")
            assert got is not None and got.mastery["counting"] == 0.5
            events = s.events_for_week("L001", since_ts=0)
            assert len(events) == 1 and events[0]["correct"] is True
        # Wrong passphrase must raise
        with pytest.raises(BadPassphraseError):
            EncryptedLearnerStore(path, "wrong").open()


def test_dp_aggregate_epsilon_shape():
    from tutor.dp_sync import aggregate
    masteries = [{"counting": 0.5, "addition": 0.5, "subtraction": 0.5,
                  "number_sense": 0.5, "word_problem": 0.5}] * 3
    agg = aggregate("C", "2026-W17", masteries, epsilon=1.0, seed=42)
    assert agg.n_learners == 3 and agg.epsilon_spent == 1.0
    for v in agg.skill_mastery.values():
        assert 0.0 <= v <= 1.0


def test_scoring_reply_language_and_codeswitch():
    from tutor.scoring import score
    item = {"id": "A001", "answer_int": 5, "stem_en": "2 plus 3?"}
    r = score(item, "cinq", lang="fr")
    assert r.correct and "cinq" in r.reply_text.lower()
    r2 = score(item, "5", lang="kin", minor_lang="en")
    # When the child code-switched, the reply should contain the EN number word
    assert "five" in r2.reply_text.lower()


def test_parse_answer_strips_asr_punctuation():
    """Whisper often emits 'Trois.' — must still match French trois → 3."""
    from tutor.scoring import parse_answer, score

    assert parse_answer("Trois.") == 3
    assert parse_answer("  trois! ") == 3
    assert parse_answer("CINQ.") == 5
    item = {"id": "N099", "answer_int": 3, "stem_en": "x"}
    assert score(item, "Trois.", lang="fr").correct


def test_demo_ui_builds():
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "false"
    pytest.importorskip("gradio", reason="Gradio not installed; demo test skipped")
    from demo import build_ui
    ui = build_ui(tap_only=True)
    assert ui is not None


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q"]))
