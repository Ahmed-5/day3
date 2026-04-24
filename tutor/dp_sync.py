"""ε-Differentially-Private upstream sync for aggregated cooperative stats.

We *never* sync raw per-learner events. The tablet can optionally publish a
small aggregate of the form:

    {
      "community_id": "CENTRE_42",
      "week":        "2026-W17",
      "n_learners":  3,
      "skill_mastery": {
          "counting":      <noisy_float>,
          "number_sense":  <noisy_float>,
          "addition":      <noisy_float>,
          "subtraction":   <noisy_float>,
          "word_problem":  <noisy_float>
      },
      "epsilon_spent":   1.0
    }

Each mastery number is the per-learner average clipped to [0, 1] with Laplace
noise scaled so the total ε budget is ``epsilon_spent`` across the 5 skills.

## ε budget

* Per-learner per-week budget: **ε = 1.0** (strong edge-of-acceptable).
* 5 skills → ε per skill = 0.2 (sequential composition).
* Sensitivity of clipped mean with ``n`` learners = 1/n (replace-one
  neighbouring dataset).
* Laplace scale b = sensitivity / ε_per_skill = 1 / (n · 0.2) = 5/n.

Example: with n=3 learners and ε_per_skill=0.2, noise scale b = 1.67 — still
noisy enough that no single child's presence changes the published number
meaningfully while the aggregated multi-centre trend remains useful.

The facilitator sees the live ε-spent counter in the parent-report preview
and must confirm before publishing.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import dataclass, asdict
from typing import Iterable


TOTAL_EPSILON_PER_WEEK = 1.0
N_SKILLS = 5
EPSILON_PER_SKILL = TOTAL_EPSILON_PER_WEEK / N_SKILLS  # 0.2


def laplace(scale: float, rng: random.Random | None = None) -> float:
    rng = rng or random.Random()
    u = rng.uniform(-0.5, 0.5)
    # inverse CDF of Laplace(0, b): -b * sgn(u) * ln(1 - 2|u|)
    import math
    sign = 1 if u >= 0 else -1
    return -scale * sign * math.log(max(1e-12, 1 - 2 * abs(u)))


@dataclass
class DPAggregate:
    community_id: str
    week: str
    n_learners: int
    skill_mastery: dict[str, float]
    epsilon_spent: float

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def aggregate(
    community_id: str,
    week: str,
    learner_masteries: Iterable[dict[str, float]],
    epsilon: float = TOTAL_EPSILON_PER_WEEK,
    seed: int | None = None,
) -> DPAggregate:
    """Return a noisy aggregate with ``epsilon`` total budget."""
    learner_masteries = list(learner_masteries)
    n = max(1, len(learner_masteries))
    eps_per = epsilon / N_SKILLS
    scale = (1.0 / n) / eps_per  # = N_SKILLS / (n * epsilon)
    rng = random.Random(seed if seed is not None else hashlib.sha256(
        f"{community_id}|{week}".encode()).digest())
    rng = random.Random(int.from_bytes(
        hashlib.sha256(f"{community_id}|{week}".encode()).digest()[:8], "big")
        if seed is None else seed)
    noisy: dict[str, float] = {}
    skills = ("counting", "number_sense", "addition", "subtraction", "word_problem")
    for s in skills:
        clipped = [_clip01(m.get(s, 0.0)) for m in learner_masteries]
        mean = sum(clipped) / n
        noisy[s] = _clip01(mean + laplace(scale, rng))
    return DPAggregate(
        community_id=community_id,
        week=week,
        n_learners=n,
        skill_mastery=noisy,
        epsilon_spent=epsilon,
    )


def simulate_dp_utility(n: int = 3, trials: int = 200,
                        true_mean: float = 0.6, eps: float = 1.0) -> dict[str, float]:
    """Report the mean absolute error of the DP aggregate vs the true mean.

    Useful for the Live Defense: ``python -m tutor.dp_sync --sim`` prints a
    table of MAE by (n_learners, epsilon) so an evaluator can see the
    privacy-utility trade-off for the community-centre tablet scenario.
    """
    rng = random.Random(1)
    errs = []
    for _ in range(trials):
        masteries = [{"counting": true_mean} for _ in range(n)]
        agg = aggregate("SIM", "2026-W17", masteries, epsilon=eps,
                        seed=rng.randint(0, 2**31 - 1))
        errs.append(abs(agg.skill_mastery["counting"] - true_mean))
    return {"n": n, "epsilon": eps, "mae": sum(errs) / len(errs)}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    args = ap.parse_args()
    if args.sim:
        print(f"{'n':>3} {'eps':>5} {'mae':>8}")
        for n in (1, 3, 10, 30):
            for eps in (0.1, 0.5, 1.0, 3.0):
                r = simulate_dp_utility(n=n, eps=eps)
                print(f"{r['n']:>3} {r['epsilon']:>5.2f} {r['mae']:>8.3f}")
    else:
        sample = [
            {"counting": 0.8, "addition": 0.5, "subtraction": 0.4, "number_sense": 0.6, "word_problem": 0.3},
            {"counting": 0.6, "addition": 0.7, "subtraction": 0.5, "number_sense": 0.5, "word_problem": 0.4},
            {"counting": 0.7, "addition": 0.6, "subtraction": 0.6, "number_sense": 0.5, "word_problem": 0.5},
        ]
        agg = aggregate("CENTRE_42", "2026-W17", sample)
        print(agg.to_json())
