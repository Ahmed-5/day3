"""Adaptive next-item selection.

Implements two competing models:

1. **BKT** — Bayesian Knowledge Tracing, one set of (p_L0, p_T, p_G, p_S)
   parameters per sub-skill.  p(L_n) evolves with the standard BKT update.
2. **Elo** — a rating-based baseline where learner ability and item
   difficulty are both Elo-rated and the next-item policy picks the item
   whose predicted p(correct) is closest to a target band (~0.75).

Both models expose the same two methods:
    - ``predict_correct(item) -> float``  probability the next response is correct
    - ``update(item, correct: bool) -> None`` observe an outcome

The ``Policy`` class layers item selection on top of a predictor.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Iterable


# ---------------------------------------------------------------------------
# BKT
# ---------------------------------------------------------------------------
@dataclass
class BKTParams:
    """Standard 4-parameter BKT."""
    p_L0: float = 0.20   # prior mastery before any interactions
    p_T: float = 0.15    # probability of transitioning from un-mastered to mastered per opportunity
    p_G: float = 0.20    # guess: correct answer given un-mastered
    p_S: float = 0.10    # slip:  incorrect answer given mastered


class BKT:
    """Per-skill BKT tracker with optional difficulty-aware guess/slip.

    Guess & slip are attenuated by item difficulty: a difficult item has lower
    guess probability and higher slip probability than an easy one.  This lets
    one BKT chain cover the full difficulty range of the skill without
    decoupling into one BKT per (skill, difficulty).
    """

    def __init__(self, skills: Iterable[str], params: BKTParams | None = None):
        params = params or BKTParams()
        self.params = params
        self.p_L: dict[str, float] = {s: params.p_L0 for s in skills}

    def _gs(self, difficulty: int) -> tuple[float, float]:
        """Difficulty-adjusted (guess, slip).  difficulty in [1..9]."""
        d = max(1, min(9, int(difficulty)))
        # easy (d=1): guess up, slip down; hard (d=9): guess down, slip up.
        guess = self.params.p_G * (1.0 - 0.05 * (d - 1))
        slip = self.params.p_S * (1.0 + 0.08 * (d - 1))
        return max(0.01, min(0.5, guess)), max(0.01, min(0.5, slip))

    def predict_correct(self, item: dict[str, Any]) -> float:
        skill = item["skill"]
        pL = self.p_L.get(skill, self.params.p_L0)
        guess, slip = self._gs(item.get("difficulty", 5))
        return pL * (1 - slip) + (1 - pL) * guess

    def update(self, item: dict[str, Any], correct: bool) -> None:
        skill = item["skill"]
        pL = self.p_L.get(skill, self.params.p_L0)
        guess, slip = self._gs(item.get("difficulty", 5))
        # Posterior p(L | obs)
        if correct:
            num = pL * (1 - slip)
            den = num + (1 - pL) * guess
        else:
            num = pL * slip
            den = num + (1 - pL) * (1 - guess)
        post = num / den if den > 1e-12 else pL
        # Learning transition
        self.p_L[skill] = post + (1 - post) * self.params.p_T

    def mastery(self) -> dict[str, float]:
        return dict(self.p_L)


# ---------------------------------------------------------------------------
# Elo baseline
# ---------------------------------------------------------------------------
@dataclass
class EloParams:
    init_learner: float = 1000.0
    init_item: float = 1000.0
    k_learner: float = 32.0
    k_item: float = 16.0
    scale: float = 400.0


class Elo:
    def __init__(self, params: EloParams | None = None):
        self.params = params or EloParams()
        self.learner: dict[str, float] = {}   # one rating per skill
        self.items: dict[str, float] = {}

    def _get_l(self, skill: str) -> float:
        return self.learner.setdefault(skill, self.params.init_learner)

    def _get_i(self, item_id: str) -> float:
        return self.items.setdefault(item_id, self.params.init_item)

    def predict_correct(self, item: dict[str, Any]) -> float:
        skill = item["skill"]
        # item-rating seed: init + 40 * (difficulty - 5) so hard items sit above 1000
        seed = self.params.init_item + 40.0 * (item.get("difficulty", 5) - 5)
        self.items.setdefault(item["id"], seed)
        diff = self._get_l(skill) - self._get_i(item["id"])
        return 1.0 / (1.0 + math.pow(10.0, -diff / self.params.scale))

    def update(self, item: dict[str, Any], correct: bool) -> None:
        skill = item["skill"]
        p = self.predict_correct(item)
        y = 1.0 if correct else 0.0
        self.learner[skill] = self._get_l(skill) + self.params.k_learner * (y - p)
        self.items[item["id"]] = self._get_i(item["id"]) + self.params.k_item * ((1 - y) - (1 - p))


# ---------------------------------------------------------------------------
# Next-item policy
# ---------------------------------------------------------------------------
@dataclass
class Policy:
    """Pick the item whose predicted p(correct) is closest to ``target``.

    A small amount of noise breaks ties and prevents the learner from being
    served the exact same item twice in a row.
    """
    target: float = 0.75
    rng: random.Random = field(default_factory=lambda: random.Random(0))

    def choose(self, predictor, items: list[dict[str, Any]],
               recent_ids: Iterable[str] = ()) -> dict[str, Any]:
        recent = set(recent_ids)
        best = None
        best_score = float("inf")
        for it in items:
            if it["id"] in recent:
                continue
            p = predictor.predict_correct(it)
            score = abs(p - self.target) + self.rng.random() * 1e-3
            if score < best_score:
                best_score = score
                best = it
        if best is None:
            # Fall back to ignoring recent filter
            best = min(items, key=lambda it: abs(predictor.predict_correct(it) - self.target))
        return best


__all__ = [
    "BKT", "BKTParams", "Elo", "EloParams", "Policy",
]
