"""Curriculum loading + indexing.

The full curriculum lives in ``data/T3.1_Math_Tutor/curriculum_full.json`` and
is produced by ``scripts/generate_curriculum.py`` from the 12-item seed.

Typical use::

    from tutor.curriculum_loader import load, by_id, by_skill
    items = load()
    a001 = by_id("A001")
    counting = by_skill("counting")
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "T3.1_Math_Tutor"
FULL = DATA_DIR / "curriculum_full.json"
SEED = DATA_DIR / "curriculum_seed.json"
PROBES = DATA_DIR / "diagnostic_probes_seed.csv"

SKILLS = ("counting", "number_sense", "addition", "subtraction", "word_problem")


@lru_cache(maxsize=1)
def load() -> list[dict[str, Any]]:
    """Return the full curriculum, falling back to the seed if full is missing."""
    path = FULL if FULL.exists() else SEED
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def by_id(item_id: str) -> dict[str, Any]:
    for it in load():
        if it["id"] == item_id:
            return it
    raise KeyError(item_id)


def by_skill(skill: str) -> list[dict[str, Any]]:
    return [it for it in load() if it["skill"] == skill]


def skill_stats() -> dict[str, int]:
    out: dict[str, int] = {s: 0 for s in SKILLS}
    for it in load():
        out[it["skill"]] = out.get(it["skill"], 0) + 1
    return out


def diagnostic_probes() -> list[dict[str, Any]]:
    """Return the 5 diagnostic probes (skill, difficulty, answer_int)."""
    import csv
    with open(PROBES, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["difficulty"] = int(r["difficulty"])
        r["answer_int"] = int(r["answer_int"])
    return rows


def localized_stem(item: dict[str, Any], lang: str) -> str:
    """Get the stem in the requested language, falling back to EN if missing."""
    key = {"en": "stem_en", "fr": "stem_fr", "kin": "stem_kin"}.get(lang, "stem_en")
    raw = item.get(key)
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    base = item.get("stem_en") or ""
    return base.strip() or "[missing question text]"


if __name__ == "__main__":
    items = load()
    print(f"Loaded {len(items)} items")
    print("Skill stats:", skill_stats())
    print("Probes:", diagnostic_probes())
