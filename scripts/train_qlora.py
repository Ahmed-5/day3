"""QLoRA fine-tune recipe for the numeracy language head.

Not run by default — requires GPU or a patient CPU (~2 h).  Ships as a
reproducible script so an evaluator can run it off-device.

Base model options (uncomment the one you pushed to HF Hub):
    BASE = "microsoft/Phi-3-mini-4k-instruct"    # ~3.8 B, int4 GGUF ~2.2 GB
    BASE = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # ~1.1 B, int4 GGUF ~600 MB

Artifacts produced::

    checkpoints/math_tutor_lora/           # adapter only
    checkpoints/math_tutor_merged/         # merged fp16
    checkpoints/math_tutor_q4.gguf         # int4 GGUF ready for llama.cpp

The merged+quantised GGUF is meant to be **pushed to Hugging Face Hub** so
community-centre facilitators can pull it on their laptops; it is too large
to ship on-device under our 75 MB budget.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# --- Data: numeracy-focused instruction pairs -------------------------------
# The seed instruction set is generated from the 76-item curriculum plus
# paraphrases in EN / FR / KIN.  We keep it small (few hundred pairs) to make
# the fine-tune quick on free-tier hardware.


def build_instruction_set(out_path: Path) -> None:
    import random
    rng = random.Random(0)
    from tutor.curriculum_loader import load

    def feedback_correct(item, lang):
        n = item["answer_int"]
        if lang == "en":
            return rng.choice([f"Great job! The answer is {n}.", f"Well done — it's {n}!"])
        if lang == "fr":
            return rng.choice([f"Bravo! La réponse est {n}.", f"Très bien — c'est {n}!"])
        return rng.choice([f"Byiza cyane! Igisubizo ni {n}.", f"Warakoze — ni {n}!"])

    def feedback_incorrect(item, lang):
        n = item["answer_int"]
        if lang == "en":
            return rng.choice([f"Good try. The correct answer is {n}.", f"Almost — let's count: it's {n}."])
        if lang == "fr":
            return rng.choice([f"Bien essayé. La bonne réponse est {n}.", f"Presque — c'est {n}."])
        return rng.choice([f"Wageragejeje neza. Igisubizo nyacyo ni {n}.", f"Hafi — ni {n}."])

    records = []
    for item in load():
        for lang in ("en", "fr", "kin"):
            stem = item.get({"en": "stem_en", "fr": "stem_fr", "kin": "stem_kin"}[lang]) \
                   or item["stem_en"]
            # One correct, one off-by-one, one random-wrong response for each item
            for kind in ("correct", "off_by_one", "wrong"):
                if kind == "correct":
                    child = str(item["answer_int"]); reply = feedback_correct(item, lang)
                elif kind == "off_by_one":
                    child = str(item["answer_int"] + rng.choice([-1, 1]))
                    reply = feedback_incorrect(item, lang)
                else:
                    wrong = rng.randint(max(0, item["answer_int"] - 3),
                                        item["answer_int"] + 3)
                    if wrong == item["answer_int"]:
                        wrong += 1
                    child = str(wrong); reply = feedback_incorrect(item, lang)
                records.append({
                    "instruction": f"A child learning math was asked: {stem!r}.",
                    "input": f"Child answered: {child!r} in {lang}.",
                    "output": reply,
                })
    rng.shuffle(records)
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records),
                        encoding="utf-8")
    print(f"Wrote {len(records)} instruction records to {out_path}")


# --- QLoRA training ---------------------------------------------------------
def run_qlora(
    base_model: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    data_path: Path = Path("data/qlora_numeracy.jsonl"),
    out_dir: Path = Path("checkpoints/math_tutor_lora"),
    epochs: int = 2,
    lora_r: int = 8,
    lora_alpha: int = 16,
) -> None:
    """The actual fine-tune.  Imports are local so the rest of the repo does
    not depend on the heavy stack."""
    from datasets import load_dataset  # type: ignore
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # type: ignore
    from transformers import (AutoModelForCausalLM, AutoTokenizer,  # type: ignore
                              BitsAndBytesConfig, TrainingArguments)
    from trl import SFTTrainer  # type: ignore
    import torch

    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(base_model, quantization_config=bnb,
                                                 device_map="auto",
                                                 trust_remote_code=True)
    model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(r=lora_r, lora_alpha=lora_alpha,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                      lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)

    ds = load_dataset("json", data_files=str(data_path), split="train")

    def fmt(r):
        return (f"<|system|>\nYou are a patient math tutor for a 5-9 year old child.\n"
                f"<|user|>\n{r['instruction']}\n{r['input']}\n<|assistant|>\n{r['output']}")

    args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        logging_steps=10,
        save_strategy="epoch",
        fp16=True,
    )
    trainer = SFTTrainer(
        model=model, tokenizer=tok, train_dataset=ds,
        formatting_func=fmt, max_seq_length=256, args=args,
    )
    trainer.train()
    trainer.save_model(str(out_dir))
    print(f"LoRA adapter saved to {out_dir}")


def merge_and_quantise(adapter_dir: Path = Path("checkpoints/math_tutor_lora"),
                      base_model: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                      merged_dir: Path = Path("checkpoints/math_tutor_merged"),
                      gguf_out: Path = Path("checkpoints/math_tutor_q4.gguf")) -> None:
    """Merge the LoRA adapter and quantise to int4 GGUF (off-device)."""
    from peft import PeftModel  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(base_model, trust_remote_code=True)
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model = model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(merged_dir)); tok.save_pretrained(str(merged_dir))
    print(f"Merged model saved to {merged_dir}")
    print(f"To produce {gguf_out}, run llama.cpp's convert.py followed by quantize "
          f"(see https://github.com/ggerganov/llama.cpp/blob/master/README.md).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-data", action="store_true",
                    help="Build the numeracy instruction JSONL from the curriculum.")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--base-model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    args = ap.parse_args()
    if args.build_data:
        Path("data").mkdir(exist_ok=True)
        build_instruction_set(Path("data/qlora_numeracy.jsonl"))
    if args.train:
        run_qlora(base_model=args.base_model)
    if args.merge:
        merge_and_quantise(base_model=args.base_model)
