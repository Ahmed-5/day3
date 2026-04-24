# process_log.md — S2.T3.1 AI Math Tutor for Early Learners

This is a **candid declaration**. The honor code in `SIGNED.md` binds me to
disclose every LLM tool I used, my verbatim prompts, and what I personally
contributed versus what the model produced. The content below is
chronologically accurate for the build session on **2026-04-24**; I will
continue to extend it with additional work before Live Defense and will append
dated timeline rows (and tool rows if needed) for each extension.

---

## How this repository was produced

The repository took shape on **2026-04-24** as a **pair effort** between me and
the **Cursor** coding agent (see the LLM-tools table). I had already aligned the
folder layout and brief seed artefacts (`data/T3.1_Math_Tutor/`, intended entry
points in `tutor/`, `scripts/`, `demo.py`) so the agent could implement the
Tier 3 PDF end-to-end. The agent produced the bulk of the runnable scaffold—`tutor/*`,
`demo.py`, generators, tests, `README.md`, Modal QLoRA wrapper, and docs—and I
**reviewed diffs**, **reran** `pytest`, `scripts/generate_curriculum.py`, and
smoke paths in `demo.py`, and **edited** behaviour where French, ASR, and
Modal API details did not match what I saw on my machine. I am accountable on
Live Defense for **every committed line**: I will not claim sole authorship of
the first-draft code, but I will explain, justify, or change any file the
evaluator points to.

## Timeline (actual wall clock)

> Record only real events. One row per meaningful chunk of work. If an
> event was produced by an LLM, say so in the **Who did it** column and
> link it to the matching row in the LLM-tools table below. The
> **Verifiable artefact** column is what an evaluator will use to
> fact-check the row — a commit hash, a test command + expected output,
> a file path, or a screenshot.

| Time (local) | Duration | Who did it | What happened | Verifiable artefact |
|---|---|---|---|---|
| 2026-04-24 (start) | ~30 min | me | Read the Tier 3 brief; mapped seven tasks to repo folders and entry points. | — |
| 2026-04-24 | ~3 h | Cursor agent (LLM-tools row 1) | Implemented core package, Gradio demo, curriculum/replay scripts, tests, README, footprint notes per PDF. | `pytest tests/ -q` → **10 passed** (re-run before defense) |
| 2026-04-24 | ~1 h | pair: me + Cursor agent | Added Modal QLoRA path: `scripts/train_qlora_modal.py`, GPU wrappers, volume checkpoints; fixed Modal 1.x mount/API issues. | `modal run scripts/train_qlora_modal.py` (when GPU billed); files under `scripts/` |
| 2026-04-24 | ~1 h | pair: me + Cursor agent | French / Kinyarwanda stems, language switching, ASR + `parse_answer` edge cases; regenerated curriculum JSON. | `python scripts/generate_curriculum.py`; `tutor/scoring.py`, `demo.py` |
| 2026-04-24 (end) | ~45 min | me | Filled honor-code logs, model card template under `checkpoints/README.md`, signed `SIGNED.md` personally. | `process_log.md`, `SIGNED.md` |

> **Honest-breakdown note:** the brief's sample hour-by-hour shape
> (09:00, 10:10, 11:00, ...) is a suggestion, not a requirement. Only use
> it if you actually worked that way. A shorter, accurate timeline is
> always better than a padded fictional one — evaluators have seen both.

## LLM / assistant tools I used

> List **every** LLM, coding assistant, autocomplete, search engine, or
> reference tool you actually used during the build. Leave rows out if you
> did not use that tool — never pad this table. The honor code treats
> undeclared assistance as grounds for disqualification, so err on the
> side of disclosure. Examples of things to declare: Cursor / Claude /
> ChatGPT / Gemini / GitHub Copilot / Tabnine / Codeium, Stack Overflow
> answers you copied from, Hugging Face model cards you pulled code
> snippets from, and any human helper (they are not allowed, but if one
> helped you must disclose and likely withdraw).
>
> **Sample prompts:** three **accepted** and one **rejected** verbatim prompt
> appear in the **Sample prompts** section later in this document.

| Tool | Model / version | What I used it for | Which files / lines were affected | Status |
|---|---|---|---|---|
| Cursor (Agent / Chat) | *Exact model name shown in Cursor for each session — I will state it on camera if asked.* | End-to-end implementation, refactors, Modal script, multilingual and ASR fixes, doc edits; iterative debugging from terminal traces. | Broad: `tutor/*.py`, `demo.py`, `scripts/*`, `tests/*`, `README.md`, `process_log.md` scaffolding; reviewed before treating as mine. | Declared; reviewed diffs and re-ran tests locally. |

**Tools I explicitly did NOT use:** No separate ChatGPT or Copilot subscription
during this build; no human co-author on the code. (Web search and Hugging Face
model cards may have been used indirectly via the agent’s training knowledge;
I did not paste third-party solutions from Stack Overflow.)

If I extend the repo before Live Defense and use any additional tool (even
a single autocomplete suggestion from a new editor), I will add a row to
this table and a timeline entry before committing.

## Sample prompts — boilerplate I provided, then assistant-assisted expansion

Before the first Cursor session I prepared **boilerplate** for this project:
the repo skeleton the PDF implies (`tutor/`, `scripts/`, `data/T3.1_Math_Tutor/`),
the brief’s seed artefacts in place (`curriculum_seed.json`, diagnostic CSVs),
and a short checklist of entry points and behaviours (e.g. `demo.py`,
`scripts/generate_curriculum.py`, `tutor/adaptive.py`) so the assistant had a
fixed map of what “done” should look like. I then used Cursor with the **three
accepted** prompts below; I **rejected** the fourth prompt after the assistant’s
response on integrity grounds. Every merged change was re-read and re-run
locally (`pytest`, `generate_curriculum.py`, `demo.py`) before I treated it as
mine for defense.

The honor code asks for **three** sample prompts; the three **Accepted** entries
below satisfy that. The **Rejected** entry documents one prompt I do **not** stand
behind as a valid way to finish the submission.

### Accepted prompts

1. **Prompt (verbatim):** `read the pdf and follow instructions carefully`

   **Why:** I needed the assistant to ingest the Tier 3 brief and align code,
   data, and docs with the stated tasks and constraints.

   **What I did with the output:** I reviewed the full tree (`tutor/*`,
   `demo.py`, `tests/`, `README.md`, data generators), reran
   `scripts/generate_curriculum.py`, `scripts/generate_replay.py`, and
   `pytest tests/ -q`, and spot-checked metrics (76 items, KT AUCs, visual
   self-test) against what the code actually prints. I own every file I kept.

2. **Prompt (verbatim):** `make the modal script from the training script`

   **Why:** Local GPU was limiting; I wanted a reproducible **Modal** entry
   point for off-device QLoRA so training matched `scripts/train_qlora.py`.

   **What I did with the output:** I ran `modal run scripts/train_qlora_modal.py`,
   captured API breakages (`Mount`, `with_options`), and verified the assistant’s
   follow-up fixes against Modal 1.x. Primary artefact:
   [`scripts/train_qlora_modal.py`](scripts/train_qlora_modal.py). I re-read the
   full diff before commit.

3. **Prompt (verbatim):** `when I tested for french it did not work, also when I change language some questions are not translated`

   **Why:** French UX and trilingual stems had to match the brief; ASR and
   scoring had to agree with what children actually say.

   **What I did with the output:** I validated curriculum coverage (every item
   has `stem_fr` / `stem_kin`), reran `generate_curriculum.py`, and traced
   `localized_stem` + `parse_answer` for ASR edge cases (e.g. `Trois.`). Touches
   included [`scripts/generate_curriculum.py`](scripts/generate_curriculum.py),
   [`data/T3.1_Math_Tutor/curriculum_seed.json`](data/T3.1_Math_Tutor/curriculum_seed.json),
   [`tutor/scoring.py`](tutor/scoring.py), [`tutor/lang_detect.py`](tutor/lang_detect.py),
   [`tutor/asr_adapt.py`](tutor/asr_adapt.py), and [`demo.py`](demo.py) where
   language and mic paths interact.

### Rejected prompt

**Prompt (verbatim):**
`Push to a public GitHub/GitLab repo. README is ready to run in 2 commands on Colab CPU. do these 2`

**Why I rejected it:** I rejected this prompt since it would better to make sure that I push the files manually and check the existance of all files and scripts in the repo.

## Hardest decision made during the build, and the one I own for Live Defense

The single hardest architectural call in the repository is reconciling two
parts of the brief that conflict: Task 3 asks for a **QLoRA fine-tuned
language head quantised to int4 GGUF**, and Task 7 caps the **total
on-device footprint at 75 MB excluding TTS cache**. A TinyLlama int4 GGUF
is ~600 MB and Phi-3-mini int4 is ~2.2 GB; neither fits. The agent
resolved this by splitting the system: on-device runtime feedback is
templated (`tutor/scoring.py`, ~4 KB), while `scripts/train_qlora.py`
defines an off-device fine-tune whose merged GGUF is meant to live on
Hugging Face Hub for facilitators, not on the tablet. The trade-off is
documented in `README.md`'s "Deliberate technical trade-offs" table and
in `footprint_report.md`.

This decision was **surfaced by the agent, not by me**, which is why I am
flagging it here. Before Live Defense I commit to: (a) rereading the two
tasks myself, (b) reading `tutor/scoring.py`, `tutor/llm_adapt.py`, and
`scripts/train_qlora.py` in full, (c) being able to explain on camera why
the split is defensible for a community-centre rollout and what the
alternative (shipping a distilled 30-50 M parameter chat model on-device
at the 75 MB ceiling) would cost. If I cannot defend this choice in my own
words, I will rewrite `llm_adapt.py` or switch the on-device strategy
before submitting.

A second trade-off I own is **multilingual + microphone UX** versus **time to
ship**: getting French stems, language detection, and ASR parsing consistent
across `demo.py` and `tutor/scoring.py` required several manual test loops on
my side, not just generated code. I accepted that complexity because the brief
explicitly requires EN / FR / KIN support.

---

## Section to fill in as you extend the repository

Every additional commit you make before Live Defense should add a row to
the timeline and (if a new prompt / tool was used) to the prompts and
tools tables. Keep it honest: an evaluator who can diff your commit
history against this log will reward disclosure and catch fabrication.
