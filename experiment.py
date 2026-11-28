import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed
from trl import SFTConfig, SFTTrainer

from dataset import held_out_cases, messages, training_cases
from inventory import grade

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def render(tokenizer, case, improved):
    return tokenizer.apply_chat_template(messages(case, improved), tokenize=False, add_generation_prompt=True)


@torch.inference_mode()
def evaluate(model, tokenizer, cases, improved):
    model.eval()
    prompts = [render(tokenizer, case, improved) for case in cases]
    config = GenerationConfig(
        do_sample=False,
        max_new_tokens=96,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=model.generation_config.eos_token_id,
    )
    tokenizer.padding_side = "left"
    results = []
    try:
        for start in range(0, len(cases), 12):
            end = start + 12
            x = tokenizer(prompts[start:end], padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
            outputs = model.generate(**x, generation_config=config)
            answers = tokenizer.batch_decode(outputs[:, x.input_ids.shape[1]:], skip_special_tokens=True)
            for case, answer in zip(cases[start:end], answers):
                flags, category = grade(case, answer)
                results.append({
                    "family": case.family.prefix,
                    "request": case.request,
                    "action": case.action,
                    "expected": case.expected(),
                    "output": answer.strip(),
                    "flags": flags,
                    "error": category,
                })
    finally:
        tokenizer.padding_side = "right"
    return results


def summarize(rows):
    calls = [row for row in rows if row["action"] != "none"]
    no_call = [row for row in rows if row["action"] == "none"]

    def count(field, group):
        return sum(row["flags"][field] for row in group)

    return {
        "json": [count("json", rows), len(rows)],
        "tool": [count("tool", rows), len(rows)],
        "arguments": [count("arguments", calls), len(calls)],
        "execution": [count("execution", calls), len(calls)],
        "false_call": [count("false_call", no_call), len(no_call)],
        "errors": dict(Counter(row["error"] for row in rows)),
    }


def train(model, tokenizer, cases, steps, out):
    records = []
    for case in cases:
        prompt = render(tokenizer, case, True)
        completion = json.dumps(case.expected(), separators=(",", ":")) + tokenizer.eos_token
        records.append({"prompt": prompt, "completion": completion})
    data = Dataset.from_list(records)
    config = SFTConfig(
        output_dir=str(out / "checkpoints"),
        per_device_train_batch_size=3,
        gradient_accumulation_steps=2,
        max_steps=steps,
        max_length=768,
        completion_only_loss=True,
        learning_rate=1e-4,
        warmup_steps=4,
        logging_steps=8,
        save_strategy="no",
        report_to=[],
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=471,
    )
    lora = LoraConfig(
        task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model.config.use_cache = False
    trainer = SFTTrainer(model=model, args=config, train_dataset=data, processing_class=tokenizer, peft_config=lora)
    started = time.perf_counter()
    trainer.train()
    seconds = time.perf_counter() - started
    trainer.model.config.use_cache = True
    trainer.model.save_pretrained(out / "adapter")
    return trainer.model, seconds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--out", type=Path, default=Path("out"))
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    set_seed(471)

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    training = training_cases()
    held_out = held_out_cases()
    report = {
        "model": MODEL, "revision": REVISION, "gpu": torch.cuda.get_device_name(),
        "seed": 471, "steps": args.steps, "train_cases": len(training), "test_cases": len(held_out),
        "train_families": sorted({case.family.prefix for case in training}),
        "test_families": sorted({case.family.prefix for case in held_out}),
        "methods": {},
    }

    def record(name, rows):
        scores = summarize(rows)
        report["methods"][name] = scores
        (args.out / f"{name}.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(f"{name}: {scores}", flush=True)

    record("default", evaluate(base, tokenizer, held_out, False))
    record("prompt", evaluate(base, tokenizer, held_out, True))
    adapted, seconds = train(base, tokenizer, training, args.steps, args.out)
    report["training_seconds"] = seconds
    record("lora", evaluate(adapted, tokenizer, held_out, True))
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
