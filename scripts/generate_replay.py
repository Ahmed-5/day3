"""Generate a synthetic student replay log for KT evaluation.

Simulates N learners, each with latent mastery per skill that improves with
practice (with noise).  Produces a CSV log:

    learner_id, t, item_id, skill, difficulty, correct

This is the held-out data used by ``kt_eval.ipynb`` to compare BKT vs Elo.
"""
from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tutor.curriculum_loader import load, SKILLS
OUT = ROOT / "data" / "T3.1_Math_Tutor" / "replay_log.csv"


def simulate(n_learners: int = 60, items_per_learner: int = 40, seed: int = 7):
    rng = random.Random(seed)
    curriculum = load()
    rows = []
    for lid in range(n_learners):
        # Each learner starts at mastery 0.05-0.40 per skill; some are strong in one skill
        mastery = {s: rng.uniform(0.05, 0.4) for s in SKILLS}
        bonus = rng.choice(list(SKILLS))
        mastery[bonus] += rng.uniform(0.1, 0.25)
        for t in range(items_per_learner):
            it = rng.choice(curriculum)
            # Probability correct from a difficulty-aware sigmoid of (mastery - difficulty/10)
            m = mastery[it["skill"]]
            d = it.get("difficulty", 5) / 10.0
            import math
            p_correct = 1.0 / (1.0 + math.exp(-6.0 * (m - d)))
            # floor at 0.03 (wild guess), ceiling at 0.97 (slip)
            p_correct = min(0.97, max(0.03, p_correct))
            correct = 1 if rng.random() < p_correct else 0
            rows.append((f"L{lid:03d}", t, it["id"], it["skill"], it["difficulty"], correct))
            # Mastery drifts up with practice, more on correct, slightly on incorrect
            mastery[it["skill"]] = min(0.98, mastery[it["skill"]] + (0.015 if correct else 0.005))
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["learner_id", "t", "item_id", "skill", "difficulty", "correct"])
        w.writerows(rows)
    print(f"Wrote {len(rows)} replay rows for {n_learners} learners to {OUT}")


if __name__ == "__main__":
    simulate()
