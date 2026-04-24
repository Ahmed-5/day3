"""Run the QLoRA fine-tune on Modal.

Why this file exists: `scripts/train_qlora.py` is a generic recipe with
defaults tuned for a mid-range GPU (≥ 16 GB). A local RTX 2050 (4 GB) is
too tight and Windows + bitsandbytes is flaky, so we wrap the training in
a Modal serverless GPU function. This file is the off-device path
described in `README.md`'s "Training the LLM" section.

One-time setup (you only do this once per machine):

    pip install modal
    modal token new              # opens a browser, pairs your laptop

Run it:

    # A) Train and save to a Modal Volume (no Hugging Face push)
    modal run scripts/train_qlora_modal.py

    # B) Train and push the merged adapter to the Hub
    #    PowerShell: $env:HF_TOKEN = "hf_xxx"
    #    bash:       export HF_TOKEN=hf_xxx
    modal run scripts/train_qlora_modal.py --push-to your-username/math-tutor-tinyllama-qlora

    # C) Bigger GPU (try Phi-3-mini once TinyLlama is working)
    modal run scripts/train_qlora_modal.py --gpu A10 --base-model microsoft/Phi-3-mini-4k-instruct

After the run, artifacts are in the ``math-tutor-checkpoints`` Modal
Volume. Pull them to your laptop with:

    modal volume get math-tutor-checkpoints /math_tutor_merged ./checkpoints/math_tutor_merged

Notes on what this is and isn't:

* Modal is **compute infrastructure**, not an LLM tool. It does NOT
  belong in the `LLM / assistant tools I used` table of `process_log.md`.
  It DOES belong in the Timeline (one row with date, GPU, wall-clock,
  and Hugging Face Hub URL of the pushed adapter).
* The instruction data (`data/qlora_numeracy.jsonl`) is built inside the
  container from the curriculum JSON, so nothing secret leaks off your
  laptop — only the public curriculum plus the training script are
  uploaded.
"""
from __future__ import annotations

import os
from pathlib import Path

import modal


APP_NAME = "math-tutor-qlora"
app = modal.App(APP_NAME)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _ignore(p: Path) -> bool:
    """Skip caches and compiled artefacts when uploading to the Modal image."""
    parts = set(p.parts)
    if parts & {"__pycache__", ".pytest_cache", ".ipynb_checkpoints"}:
        return True
    return p.suffix in (".pyc", ".pyo")


image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch>=2.3",
        "transformers>=4.44",
        "peft>=0.11",
        "bitsandbytes>=0.43",
        "accelerate>=0.33",
        "datasets>=2.19",
        "trl>=0.11",
        "huggingface_hub>=0.24",
        "sentencepiece>=0.2",
    )
    # Modal 1.x no longer has modal.Mount; we attach local source via the
    # image builder itself. Only the three dirs we actually need are
    # shipped, so uploads are small (< 1 MB) and runs/checkpoints/.venv
    # never leave your laptop.
    .add_local_dir(REPO_ROOT / "scripts", "/repo/scripts", ignore=_ignore)
    .add_local_dir(REPO_ROOT / "tutor", "/repo/tutor", ignore=_ignore)
    .add_local_dir(REPO_ROOT / "data", "/repo/data", ignore=_ignore)
)

VOLUME = modal.Volume.from_name("math-tutor-checkpoints", create_if_missing=True)


# ---------------------------------------------------------------------------
# Training core (plain Python) + one thin Modal wrapper per supported GPU
# ---------------------------------------------------------------------------
# Modal 1.x removed ``Function.with_options(gpu=...)``, so we can no longer
# pick the GPU at invocation time. Instead we define one Modal function per
# GPU type; all of them share ``_core`` as the actual training body and the
# same container image. The local entrypoint picks which wrapper to call.
def _core(
    base_model: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    epochs: int = 2,
    max_seq_length: int = 256,
    per_device_batch_size: int = 4,
    grad_accum: int = 4,
    lora_r: int = 8,
    lora_alpha: int = 16,
    push_to: str | None = None,
    hf_token: str | None = None,
) -> dict:
    """Build data → QLoRA fine-tune → merge → (optional) push to HF Hub."""
    import sys
    import time
    import torch

    sys.path.insert(0, "/repo")
    os.chdir("/repo")

    from datasets import load_dataset
    from peft import (
        LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training,
    )
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer,
        BitsAndBytesConfig,
    )
    from trl import SFTConfig, SFTTrainer

    from scripts.train_qlora import build_instruction_set

    # --- 1. Build the instruction JSONL inside the container -----------------
    data_dir = Path("/repo/data")
    data_dir.mkdir(exist_ok=True)
    data_path = data_dir / "qlora_numeracy.jsonl"
    if not data_path.exists():
        build_instruction_set(data_path)
    print(f"[modal] Instruction data: {data_path} "
          f"({sum(1 for _ in data_path.open(encoding='utf-8'))} rows)")

    # --- 2. Load base model in 4-bit NF4 ------------------------------------
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    print(f"[modal] Loading {base_model} in 4-bit NF4...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    lora = LoraConfig(
        r=lora_r, lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    # --- 3. Train -----------------------------------------------------------
    ds = load_dataset("json", data_files=str(data_path), split="train")

    def fmt(r):
        return (
            "<|system|>\nYou are a patient math tutor for a 5-9 year old child.\n"
            f"<|user|>\n{r['instruction']}\n{r['input']}\n<|assistant|>\n{r['output']}"
        )

    adapter_dir = Path("/checkpoints/math_tutor_lora")
    cfg_kwargs = dict(
        output_dir=str(adapter_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=per_device_batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        logging_steps=5,
        save_strategy="epoch",
        bf16=True,
        optim="paged_adamw_8bit",
        report_to="none",
    )
    # trl renamed ``max_seq_length`` → ``max_length`` on SFTConfig partway
    # through the 0.12 → 1.x series. Try the modern name, fall back to the
    # legacy one so this script works across both.
    try:
        args = SFTConfig(max_length=max_seq_length, **cfg_kwargs)
    except TypeError:
        args = SFTConfig(max_seq_length=max_seq_length, **cfg_kwargs)
    trainer = SFTTrainer(
        model=model,
        processing_class=tok,
        train_dataset=ds,
        formatting_func=fmt,
        args=args,
    )
    t0 = time.time()
    trainer.train()
    train_secs = time.time() - t0
    trainer.save_model(str(adapter_dir))
    print(f"[modal] LoRA adapter saved to {adapter_dir} "
          f"(trained in {train_secs/60:.1f} min)")

    # --- 4. Merge adapter into base in bf16 ---------------------------------
    del model, trainer
    torch.cuda.empty_cache()
    print("[modal] Merging adapter into base (bf16)...")
    base = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.bfloat16, trust_remote_code=True,
    )
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    merged_dir = Path("/checkpoints/math_tutor_merged")
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir))
    tok.save_pretrained(str(merged_dir))
    print(f"[modal] Merged model saved to {merged_dir}")

    VOLUME.commit()

    # --- 5. Optional push to Hugging Face Hub -------------------------------
    pushed_url = None
    if push_to:
        if not hf_token:
            print(f"[modal] No HF_TOKEN provided; skipping push to {push_to}.")
        else:
            from huggingface_hub import login
            login(token=hf_token)
            print(f"[modal] Pushing merged model to https://huggingface.co/{push_to} ...")
            merged.push_to_hub(push_to)
            tok.push_to_hub(push_to)
            pushed_url = f"https://huggingface.co/{push_to}"
            print(f"[modal] Done: {pushed_url}")

    return {
        "base_model": base_model,
        "train_seconds": round(train_secs, 1),
        "adapter_dir": str(adapter_dir),
        "merged_dir": str(merged_dir),
        "pushed_url": pushed_url,
        "per_device_batch_size": per_device_batch_size,
        "grad_accum": grad_accum,
        "max_seq_length": max_seq_length,
        "epochs": epochs,
    }


# One thin Modal-function wrapper per GPU we want to support. All share the
# same image, volume, and timeout; the only thing that varies is ``gpu=``.
_FN_KWARGS = dict(image=image, volumes={"/checkpoints": VOLUME}, timeout=60 * 60)


@app.function(gpu="T4", **_FN_KWARGS)
def train_on_t4(**kw) -> dict:
    return _core(**kw)


@app.function(gpu="L4", **_FN_KWARGS)
def train_on_l4(**kw) -> dict:
    return _core(**kw)


@app.function(gpu="A10", **_FN_KWARGS)
def train_on_a10(**kw) -> dict:
    return _core(**kw)


@app.function(gpu="A100-40GB", **_FN_KWARGS)
def train_on_a100(**kw) -> dict:
    return _core(**kw)


GPU_DISPATCH = {
    "T4": train_on_t4,
    "L4": train_on_l4,
    "A10": train_on_a10,
    "A100-40GB": train_on_a100,
    "A100": train_on_a100,  # friendly alias
}


# ---------------------------------------------------------------------------
# Local entrypoint (CLI via `modal run scripts/train_qlora_modal.py ...`)
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main(
    gpu: str = "T4",
    base_model: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    epochs: int = 2,
    max_seq_length: int = 256,
    batch_size: int = 4,
    grad_accum: int = 4,
    lora_r: int = 8,
    lora_alpha: int = 16,
    push_to: str = "",
):
    """CLI entry. `modal run scripts/train_qlora_modal.py --gpu L4 --push-to user/repo`."""
    gpu_key = gpu.upper()
    fn = GPU_DISPATCH.get(gpu_key)
    if fn is None:
        raise SystemExit(
            f"[local] Unknown --gpu {gpu!r}. "
            f"Pick one of: {sorted(GPU_DISPATCH)}"
        )

    hf_token = os.environ.get("HF_TOKEN", "")
    if push_to and not hf_token:
        print("[local] WARNING: --push-to was given but HF_TOKEN is not in your local env.")
        print("[local]          On PowerShell:  $env:HF_TOKEN = 'hf_xxx'")
        print("[local]          On bash:        export HF_TOKEN=hf_xxx")

    print(f"[local] Kicking off QLoRA on Modal ({gpu_key}, base={base_model})...")
    result = fn.remote(
        base_model=base_model,
        epochs=epochs,
        max_seq_length=max_seq_length,
        per_device_batch_size=batch_size,
        grad_accum=grad_accum,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        push_to=push_to or None,
        hf_token=hf_token or None,
    )
    print("[local] Done. Summary:")
    for k, v in result.items():
        print(f"[local]   {k}: {v}")
    print()
    print("[local] To pull the merged model locally:")
    print("[local]   modal volume get math-tutor-checkpoints "
          "/math_tutor_merged ./checkpoints/math_tutor_merged")
