"""SFT warm start for the accountability coach. Writes a new adapter directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from accountability_env.garbage import audit_sft_rows
from accountability_env.observe import MetricsCallback, RunLog
from accountability_env.plot_metrics import write_loss_plot
from accountability_env.policy import _tool_schemas

ROOT = Path(__file__).resolve().parent
DEFAULT_TRAIN = ROOT / "data" / "reconciled" / "sft_tool_day1_train.jsonl"
DEFAULT_EVAL = ROOT / "data" / "reconciled" / "sft_tool_day1_holdout.jsonl"
DEFAULT_OUT = ROOT / "outputs" / "sft_day1"
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


def load_rows(path: Path, limit: int | None) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                row = json.loads(line)
                rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def to_dataset(rows: list[dict], with_tools: bool = False) -> Dataset:
    payload = []
    tools = _tool_schemas() if with_tools else None
    for row in rows:
        item = {"prompt": row["prompt"], "completion": row["completion"]}
        if tools is not None:
            item["tools"] = tools
        payload.append(item)
    return Dataset.from_list(payload)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--limit", type=int, default=4000)
    parser.add_argument("--eval-limit", type=int, default=256)
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--with-tools", action="store_true")
    args = parser.parse_args()

    train_limit = None if args.limit <= 0 else args.limit
    eval_limit = None if args.eval_limit <= 0 else args.eval_limit
    train_rows = load_rows(args.train_path, train_limit)
    eval_rows = load_rows(args.eval_path, eval_limit) if args.eval_path.exists() else []
    train_audit = audit_sft_rows(train_rows)
    eval_audit = audit_sft_rows(eval_rows) if eval_rows else None
    if train_audit["garbage"]:
        raise RuntimeError(f"refusing to train on garbage SFT rows: {train_audit}")

    log = RunLog(args.output_dir)
    log.event(
        "sft_start",
        train_rows=len(train_rows),
        eval_rows=len(eval_rows),
        max_steps=args.max_steps,
        with_tools=args.with_tools,
        adapter=str(args.adapter) if args.adapter else None,
    )
    log.metric({"kind": "train_audit", **train_audit})
    if eval_audit:
        log.metric({"kind": "eval_audit", **eval_audit})

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_mps = torch.backends.mps.is_available()
    config = SFTConfig(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        max_steps=args.max_steps,
        learning_rate=2e-4,
        logging_steps=10,
        logging_first_step=True,
        eval_strategy="steps" if eval_rows else "no",
        eval_steps=args.eval_steps,
        save_steps=args.max_steps,
        save_total_limit=1,
        report_to="none",
        max_length=1024 if args.with_tools else 768,
        completion_only_loss=True,
        packing=False,
        bf16=False,
        fp16=False,
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        log_level="info",
    )
    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    if args.adapter is not None:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, local_files_only=True, dtype=torch.float32
        )
        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=True)
        peft_config = None
    else:
        model = MODEL_NAME
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=to_dataset(train_rows, with_tools=args.with_tools),
        eval_dataset=to_dataset(eval_rows, with_tools=args.with_tools) if eval_rows else None,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=[MetricsCallback(log)],
    )
    trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    summary = {
        "saved": str(args.output_dir),
        "rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "max_steps": args.max_steps,
        "mps": use_mps,
        "train_audit": train_audit,
        "eval_audit": eval_audit,
    }
    log.write_json("train_summary.json", summary)
    plot_path = write_loss_plot(args.output_dir)
    if plot_path:
        summary["loss_plot"] = str(plot_path)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
