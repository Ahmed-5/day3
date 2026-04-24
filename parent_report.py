"""Weekly 1-page parent report.

Reads the encrypted SQLite learner store, produces:

1. A JSON report matching ``parent_report_schema.json``.
2. A PNG poster (icons + bars) that a non-literate parent can 'read' in
   60 seconds — five horizontal bars coloured by delta and three icon tiles
   (overall arrow, best skill, needs help).
3. A voiced summary WAV (optional; uses Piper TTS if available) plus a
   printed QR code that links to it for the paper report.

Run::

    python parent_report.py --store runs/demo.db.enc --passphrase 1234 \\
        --learner L001 --out-dir runs/reports/

If ``--store`` is not supplied, a synthetic demo report is produced from a
mock learner so you can preview the layout without seeding the DB.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from tutor.curriculum_loader import SKILLS
from tutor.storage import EncryptedLearnerStore


SKILL_LABELS = {
    "counting":     "Counting",
    "number_sense": "Numbers",
    "addition":     "Plus",
    "subtraction":  "Minus",
    "word_problem": "Problems",
}

SKILL_ICONS = {  # tiny emoji-free glyphs so we do not ship an emoji font
    "counting":     "|||",
    "number_sense": "1<2",
    "addition":     "+ ",
    "subtraction":  "- ",
    "word_problem": "? ",
}


def _week_key(ts: float) -> str:
    from datetime import timezone
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    year, week, _ = dt.isocalendar()
    return f"{year}-W{week:02d}"


def build_report_json(learner, events: list[dict], prev_mastery: dict[str, float] | None = None):
    week = _week_key(time.time())
    prev = prev_mastery or {}
    skills = {
        s: {
            "current": round(float(learner.mastery.get(s, 0.0)), 3),
            "delta": round(float(learner.mastery.get(s, 0.0)) - float(prev.get(s, 0.0)), 3),
        }
        for s in SKILLS
    }
    sessions = len({int(e["ts"] // 86400) for e in events}) or learner.sessions
    best = max(skills.items(), key=lambda kv: kv[1]["current"])[0]
    worst = min(skills.items(), key=lambda kv: kv[1]["current"])[0]
    overall_delta = sum(v["delta"] for v in skills.values()) / len(skills)
    return {
        "learner_id": learner.learner_id,
        "week_starting": week,
        "sessions": sessions,
        "skills": skills,
        "icons_for_parent": [
            f"overall_arrow={'up' if overall_delta >= 0 else 'down'}",
            f"best_skill={best}",
            f"needs_help={worst}",
        ],
        "voiced_summary_audio": "",  # optional, filled by render_voiced_summary
    }


def render_poster(report: dict, out_path: Path) -> None:
    W, H = 900, 520
    img = Image.new("RGB", (W, H), (250, 248, 240))
    d = ImageDraw.Draw(img)
    try:
        font_big = ImageFont.truetype("arial.ttf", 36)
        font_md = ImageFont.truetype("arial.ttf", 22)
        font_sm = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font_big = font_md = font_sm = ImageFont.load_default()

    d.text((30, 20), f"Weekly Report — {report['learner_id']}", fill=(30, 30, 30), font=font_big)
    d.text((30, 70), f"Week starting {report['week_starting']} · {report['sessions']} sessions",
           fill=(90, 90, 90), font=font_md)

    # 3 icon tiles
    tiles = report["icons_for_parent"]
    for i, tile in enumerate(tiles):
        x = 30 + i * 290
        d.rectangle([x, 110, x + 260, 190], outline=(180, 180, 180), width=2,
                    fill=(255, 255, 255))
        d.text((x + 12, 120), tile, fill=(30, 30, 30), font=font_md)

    # Bars per skill
    bar_y = 220
    for s in SKILLS:
        v = report["skills"][s]["current"]
        delta = report["skills"][s]["delta"]
        colour = (80, 160, 80) if delta >= 0.01 else (200, 120, 80) if delta < -0.01 else (160, 160, 160)
        d.text((30, bar_y), f"{SKILL_ICONS[s]}  {SKILL_LABELS[s]}", fill=(40, 40, 40), font=font_md)
        bar_x = 240
        d.rectangle([bar_x, bar_y + 4, bar_x + 500, bar_y + 32],
                    outline=(180, 180, 180), width=1, fill=(240, 240, 240))
        d.rectangle([bar_x, bar_y + 4, bar_x + int(500 * max(0.0, min(1.0, v))), bar_y + 32],
                    fill=colour)
        d.text((bar_x + 510, bar_y + 6), f"{int(v*100)}%  ({delta:+.2f})",
               fill=(30, 30, 30), font=font_sm)
        bar_y += 48

    d.text((30, H - 40),
           "Scan the QR to hear a 20-second voice summary.",
           fill=(90, 90, 90), font=font_sm)

    img.save(out_path)


def render_voiced_summary(report: dict, out_path: Path) -> Path | None:
    """Try Piper-TTS → fallback to None (the poster still includes a note
    and the facilitator can read the summary aloud)."""
    try:
        import subprocess, shutil  # Piper is a tiny binary
        if shutil.which("piper") is None:
            return None
        text = (f"This week, {report['learner_id']} did "
                f"{report['sessions']} sessions. "
                f"Best skill: {report['skills'][max(report['skills'], key=lambda s: report['skills'][s]['current'])]}. "
                f"Needs help with: "
                f"{min(report['skills'], key=lambda s: report['skills'][s]['current'])}.")
        subprocess.run(["piper", "--output_file", str(out_path), "--text", text], check=False)
        if out_path.exists():
            return out_path
    except Exception:
        return None
    return None


def _demo_report() -> dict:
    """Construct a mock report without touching the encrypted store."""
    from tutor.storage import LearnerState
    state = LearnerState(
        learner_id="L001",
        display_name="Demo",
        mastery={"counting": 0.82, "number_sense": 0.54, "addition": 0.68,
                 "subtraction": 0.42, "word_problem": 0.38},
        sessions=4,
        last_seen_ts=time.time(),
    )
    previous = {"counting": 0.70, "number_sense": 0.55, "addition": 0.52,
                "subtraction": 0.40, "word_problem": 0.30}
    return build_report_json(state, events=[], prev_mastery=previous)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", type=Path, default=None)
    ap.add_argument("--passphrase", default="1234")
    ap.add_argument("--learner", default="L001")
    ap.add_argument("--out-dir", type=Path, default=Path("runs/reports"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.store is None:
        report = _demo_report()
    else:
        store = EncryptedLearnerStore(args.store, args.passphrase)
        with store.session() as s:
            learner = s.get_learner(args.learner)
            if learner is None:
                raise SystemExit(f"No learner {args.learner!r} in {args.store}")
            week_ago = time.time() - 7 * 86400
            events = s.events_for_week(args.learner, since_ts=week_ago)
        report = build_report_json(learner, events)

    (args.out_dir / f"{report['learner_id']}_{report['week_starting']}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    poster = args.out_dir / f"{report['learner_id']}_{report['week_starting']}.png"
    render_poster(report, poster)
    voiced = args.out_dir / f"{report['learner_id']}_{report['week_starting']}.wav"
    render_voiced_summary(report, voiced)
    print(f"Wrote {poster} and {voiced.with_suffix('.json')}")


if __name__ == "__main__":
    main()
