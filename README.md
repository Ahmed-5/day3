# AI Math Tutor for Early Learners · S2.T3.1

**AIMS KTT Hackathon · Tier 3 · 240-minute build**

An on-device, offline, multilingual (Kinyarwanda / French / English) math
tutor for children aged 5–9. Teaches counting, number sense, addition,
subtraction, and simple word problems through visuals, voice, and tap.
Adapts to the learner via Bayesian Knowledge Tracing. Stores progress in an
encrypted SQLite file. Publishes optional ε-differentially-private
aggregates to give community-centre supervisors a view of cohort progress
without leaking any one child's data.

## Two-command reproduce on a free Colab CPU

```bash
pip install -r requirements.txt
python scripts/generate_curriculum.py && python scripts/generate_replay.py && \
    python -m pytest tests/ -q && python demo.py
```

That chain: installs deps, builds the 76-item curriculum, generates the
2 400-row synthetic replay log, runs the 8-test smoke suite (should pass in
< 15 s), and launches the Gradio demo.

## What's in the repo

```
tutor/                        # 48 KB on-device package
    __init__.py
    adaptive.py               # BKT + Elo baseline + next-item policy
    asr_adapt.py              # Whisper-tiny wrapper + tap fallback
    curriculum_loader.py      # 76 items, 5 sub-skills, 3 languages
    dp_sync.py                # ε-differentially-private aggregation
    lang_detect.py            # KIN / FR / EN / mix detection
    llm_adapt.py              # Optional GGUF; templates by default
    scoring.py                # Deterministic feedback strings
    storage.py                # AES-GCM-wrapped SQLite progress store
    visual.py                 # Scene renderer + blob counter

data/T3.1_Math_Tutor/
    curriculum_seed.json      # 12 hand-written items (given)
    curriculum_full.json      # 76 items generated from seed + procedural
    diagnostic_probes_seed.csv
    child_utt_sample_seed.csv
    child_utt_index.md
    parent_report_schema.json
    replay_log.csv            # 60 learners × 40 interactions for KT eval
    qlora_numeracy.jsonl      # 684 instruction pairs for QLoRA

scripts/
    generate_curriculum.py    # Expand seed to 76 items
    generate_replay.py        # Synthesise student replay
    kt_eval_smoke.py          # CLI AUC evaluator
    train_qlora.py            # Off-device QLoRA + merge + quantise recipe

tests/test_end_to_end.py      # 8 fast smoke tests (< 15 s total)

demo.py                       # Gradio child-facing UI
parent_report.py              # 1-page weekly report (PNG + JSON)
kt_eval.ipynb                 # BKT vs Elo AUC notebook
footprint_report.md           # du -sh + per-component size breakdown
process_log.md                # Hour-by-hour timeline + LLM declaration
SIGNED.md                     # Honor code (sign before defending)
LICENSE                       # MIT
requirements.txt
```

## Key results

| Metric | Value |
|---|---|
| Curriculum size | **76 items** across 5 sub-skills |
| Visual grounding (blob counter) self-test | **100 %** on 42-scene battery |
| BKT vs Elo pooled AUC (online, held-out replay) | **0.709** / **0.792** (Elo wins on this synthetic replay — documented in notebook) |
| Lang-detect on 10 fixtures | **10 / 10** |
| DP aggregate MAE at n=3, ε=1.0 | 0.42 (drops to 0.16 at n=10) |
| Median submit latency (tap mode) | ≈ **15 ms** on CPU |
| `tutor/` on-device footprint | **~48 KB of code**, < 1 MB total in tap mode, ≈ 75 MB with Whisper-tiny cached |

## Product & Business adaptation

### The first 90 seconds (6-year-old Kinyarwanda-at-home learner)

0 s — Warm welcome in Kinyarwanda: *"Urakaze! Reka dukine ibibazo by'imibare."*
      No signup, no account creation, no microphone permission popup.
6 s — First task is a **tap-only** compare-two-numbers item (e.g. 2 vs 5).
      No speech required; child learns the tap motion.
16 s — Regardless of correctness, upbeat voiced feedback in Kinyarwanda
      ("great try!") and a new tap item.
45 s — A counting item with a rendered scene (3 goats) — still tap answer.
60 s — First invitation to speak: *"Vuga umubare"* ("say the number") with
      a cartoon microphone. Tap remains available.
90 s — BKT-selected item, learner's choice of voice or tap.

**10-second silence fallback** (mandatory): if no input for 10 s, the tutor
says *"Nibibiri. Reka dubare hamwe"* ("it's okay, let's count together")
and replays the item with the visual highlighted.

### Community-centre tablet shared across 3 children

Hardware: a sub-$80 Android tablet (e.g. Alcatel 1T 10). Rollout:

* **Learner switch:** PIN-less pictograph picker on the home screen — three
  photos taken during enrolment. Each photo maps to a learner row in the
  encrypted SQLite file. Facilitator can add / retire learners via a
  hidden long-press + PIN menu.
* **Privacy:** the SQLite file is AES-GCM-encrypted with a facilitator
  passphrase. A rebooted tablet cannot read learner progress without the
  passphrase, so a lost tablet leaks at most the encrypted blob.
* **Graceful reboot:** on cold start the tutor runs a 500 ms integrity
  check on the DB; if decryption fails, it bootstraps a fresh store and
  informs the facilitator (not the child) via a small on-screen banner.
* **No models cached:** if the Whisper-tiny cache is missing (e.g. tablet
  was reset), the tutor auto-switches to tap-only mode — the child's
  session is never blocked on a network call.

### 1-page weekly parent report (non-literate parent in 60 s)

Generated by `python parent_report.py`:

* Five horizontal bars (one per skill), colour-coded green (progress) /
  orange (slipping) / grey (flat). Labels include a tiny glyph so a parent
  scanning the page sees the semantic without reading.
* Three summary tiles: **overall arrow** (↑/↓), **best skill**, **needs
  help**.
* QR code on the bottom of the poster → a short voiced summary (20 s)
  generated by Piper TTS. Works without internet: the QR can point at a
  short cached WAV on the tablet's SD card.

### Dyscalculia early-warning (stretch)

`tutor/adaptive.py` exposes `BKT.mastery()`; a 3-session rolling window
that shows flat mastery on counting + number_sense despite difficulty drops
flags an `EARLY_WARNING` entry in the next parent report ("consider a
teacher check-up").

## Deliberate technical trade-offs

| Trade-off | Choice | Why |
|---|---|---|
| LLM on-device vs. template feedback | **Templates** | Phi-3 / TinyLlama int4 GGUF is 0.6–2 GB; busts the 75 MB budget. LLM is trained off-device and used by facilitators to regenerate curriculum variants. |
| Whisper size vs. footprint | **Default `small` int8** in code (`MTUT_WHISPER_SIZE`); **`tiny`** for minimal cache | `tiny` is weak on French; demo defaults to `small` for trilingual use; tap fallback always available. |
| BKT vs DKT | **BKT** | 5-float state per skill fits trivially in encrypted SQLite; the DKT GRU would add ~200 KB of weights per skill with marginal AUC gain on the synthetic replay. |
| SQLCipher vs AES-GCM-wrapped SQLite | **AES-GCM wrap** | SQLCipher ships a C build that bloats install size; wrap buys us the same at-rest guarantee for ~8 KB of Python. |
| OwlViT vs blob counter | **Blob counter** | 6.7 KB vs 120 MB. Accuracy 100 % on the 42-scene self-test is enough for P1–P3 counting items. |

## Logging (debug ASR / LLM / HTTP)

```powershell
$env:MTUT_LOG_LEVEL = "DEBUG"   # INFO default; DEBUG = more ASR + routing detail
$env:MTUT_LOG_HTTP = "1"        # optional: log httpx/httpcore (HF downloads, Gradio)
$env:MTUT_ASR_VAD = "1"         # optional: enable VAD in faster-whisper (default off;
                                # off is usually better for short French/English clips)
python demo.py
```

## Microphone / speech in the demo

The Gradio UI can take **voice** answers, but that path needs **Whisper** via
**[faster-whisper](https://github.com/SYSTRAN/faster-whisper)**. It is
**not** installed by the minimal `pip install -r requirements.txt` (to keep
the default footprint small). Without it, the app still runs: the mic is
shown but transcription is a no-op and you should use the text box — the
demo banner explains this.

```bash
pip install faster-whisper
python demo.py
```

**Usage:** allow the microphone for your browser on `127.0.0.1`, click the
mic, **stop recording**, then click **Submit** (answers are not sent until
you submit). If you use `python demo.py --tap-only`, uncheck *Tap-only mode*
in the UI after installing faster-whisper so `load_asr()` runs again.

Harmless **Windows noise:** when you close the browser tab, Gradio’s asyncio
layer may print `ConnectionResetError: WinError 10054`; that is unrelated to
speech quality. If transcription is always empty with faster-whisper
installed, install [ffmpeg](https://ffmpeg.org/) and try again.

**French / English mic:** the demo does **not** pitch-shift audio for `fr` /
`en` (only a gentle shift for `kin`). **VAD is off by default** — if you need
it, set `MTUT_ASR_VAD=1`. Watch **`MTUT_LOG_LEVEL=DEBUG`** lines from
`tutor.asr_adapt` if French still fails (path, duration, whisper language,
retries).

**French quality:** OpenAI **Whisper `tiny`** is poor on French. This repo
defaults to **`small`** (set via `MTUT_WHISPER_SIZE`, first download ~500 MB).
For even better French (slower CPU), try `medium`. For tablets / CI only,
use `MTUT_WHISPER_SIZE=tiny`. Optional: `MTUT_WHISPER_BEAM=5` (default for
non-tiny models) trades speed for accuracy.

```powershell
$env:MTUT_WHISPER_SIZE = "small"   # default; use medium for harder French
$env:MTUT_WHISPER_SIZE = "tiny"    # smallest / fastest, weak French
python demo.py
```

## How to run individual pieces

```bash
python -m tutor.visual --test        # visual grounding self-test → 42/42 = 100 %
python -m tutor.lang_detect          # lexicon-based language detector fixtures
python -m tutor.dp_sync --sim        # DP privacy-utility table
python -m scripts.kt_eval_smoke      # CLI BKT vs Elo AUC
jupyter notebook kt_eval.ipynb       # notebook version with per-skill bars
python parent_report.py              # demo poster → runs/reports/
python demo.py --tap-only            # Gradio UI without microphone
```

## Training the LLM (off-device)

```bash
python -m scripts.train_qlora --build-data      # 684 instruction pairs
python -m scripts.train_qlora --train           # QLoRA on GPU (2 epochs, ~30 min on a T4)
python -m scripts.train_qlora --merge           # merge + export merged fp16
# then use llama.cpp convert.py + quantize → math_tutor_q4.gguf
# push to Hugging Face Hub for facilitator pull
```

## Live Defense hosting checklist

- [ ] Public GitHub / GitLab URL
- [ ] Model card on Hugging Face Hub (only if you ran QLoRA)
- [ ] `data/T3.1_Math_Tutor/*` committed (or linked for > 100 MB)
- [ ] `process_log.md` filled in with **your actual** hours, prompts, and
      hardest decision
- [ ] `SIGNED.md` signed with your full name and today's date
- [ ] `pip install -r requirements.txt && python -m pytest tests/ -q` runs
      green on a clean clone

## License

MIT — see `LICENSE`.
