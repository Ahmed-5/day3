"""Quick smoke test of BKT vs Elo on the replay (used from CLI + kt_eval.ipynb)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tutor.adaptive import BKT, Elo
from tutor.curriculum_loader import by_id, SKILLS


def run_predictor(factory, df):
    preds, truths, skills = [], [], []
    for _, grp in df.groupby("learner_id", sort=False):
        model = factory()
        for _, row in grp.iterrows():
            item = by_id(row.item_id)
            preds.append(model.predict_correct(item))
            truths.append(int(row.correct))
            skills.append(row.skill)
            model.update(item, bool(row.correct))
    return pd.DataFrame({"p": preds, "y": truths, "skill": skills})


def main():
    replay = pd.read_csv("data/T3.1_Math_Tutor/replay_log.csv")
    print(f"replay: {len(replay)} interactions, {replay.learner_id.nunique()} learners")
    bkt = run_predictor(lambda: BKT(SKILLS), replay)
    elo = run_predictor(Elo, replay)
    print(f"  BKT overall AUC = {roc_auc_score(bkt.y, bkt.p):.3f}")
    print(f"  Elo overall AUC = {roc_auc_score(elo.y, elo.p):.3f}")
    for s in sorted(replay.skill.unique()):
        b = bkt[bkt.skill == s]; e = elo[elo.skill == s]
        if b.y.nunique() > 1 and e.y.nunique() > 1:
            print(f"    {s:>14}  BKT={roc_auc_score(b.y, b.p):.3f}  Elo={roc_auc_score(e.y, e.p):.3f}")


if __name__ == "__main__":
    main()
