"""GRPO in the live gym. Reward comes from the checker only."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer
from trl.chat_template_utils import qwen3_schema

from accountability_env.constants import TURN_BUDGET
from accountability_env.env import load_users
from accountability_env.gym_api import SYSTEM_PROMPT, CoachGym, is_holdout
from accountability_env.observe import MetricsCallback, RunLog
from accountability_env.plot_metrics import write_loss_plot
from accountability_env.train_sft import MODEL_NAME

ROOT = Path(__file__).resolve().parent
DEFAULT_SFT = ROOT / "outputs" / "sft_month_memory_tools"
DEFAULT_OUT = ROOT / "outputs" / "grpo_month_memory"


def pick_train_users(limit: int) -> list[dict]:
    users = [user for user in load_users() if not is_holdout(user["id"])]
    cells: dict[tuple[str, int], list[dict]] = {}
    for user in users:
        key = (user["cue_style"], int(user["checkin_every"]))
        cells.setdefault(key, []).append(user)
    chosen: list[dict] = []
    while len(chosen) < limit and any(cells.values()):
        for key in sorted(cells):
            if cells[key] and len(chosen) < limit:
                chosen.append(cells[key].pop(0))
    return chosen


def make_dataset(limit: int, days: int) -> Dataset:
    rows = []
    for user in pick_train_users(limit):
        rows.append(
            {
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": ""},
                ],
                "seed": 0,
                "user_id": user["id"],
                "days": days,
            }
        )
    return Dataset.from_list(rows)


REWARD_LOG: list[dict] = []


def gym_reward(environments, prompts, completions, **kwargs) -> list[float]:
    del kwargs
    n = len(completions)
    rewards = []
    for env in environments[:n]:
        score = float(env._force_score())
        rewards.append(score)
        state = env._inspect()
        REWARD_LOG.append(
            {
                "reward": score,
                "month_reward": state["month_reward"],
                "objectives": env._objectives(),
                "day": state["day"],
                "horizon": state["horizon"],
                "closed": state["closed"],
                "user_id": state["user_id"],
                "checkin_every": state["checkin_every"],
                "cue_style": state["cue_style"],
            }
        )
    if len(rewards) != n:
        raise RuntimeError(f"expected {n} environment rewards, got {len(rewards)}")
    tied = 0
    if len(rewards) >= 2 and len(set(round(value, 4) for value in rewards)) == 1:
        tied = 1
    REWARD_LOG.append(
        {
            "kind": "group",
            "mean_reward": sum(rewards) / len(rewards),
            "tied": tied,
            "n": len(rewards),
        }
    )
    del prompts
    return rewards


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft-adapter", type=Path, default=DEFAULT_SFT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--users", type=int, default=16)
    parser.add_argument("--days", type=int, default=7)
    args = parser.parse_args()

    os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")
    log = RunLog(args.output_dir)
    log.event(
        "grpo_start",
        steps=args.max_steps,
        users=args.users,
        days=args.days,
        adapter=str(args.sft_adapter),
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Qwen2.5 tool calls use the same <tool_call> JSON shape as Qwen3.
    tokenizer.response_schema = qwen3_schema

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, local_files_only=True, dtype=torch.float32
    )
    if args.sft_adapter.exists():
        model = PeftModel.from_pretrained(model, str(args.sft_adapter), is_trainable=True)

    dataset = make_dataset(args.users, args.days)
    config = GRPOConfig(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=2,
        num_generations=2,
        max_steps=args.max_steps,
        learning_rate=1e-5,
        logging_steps=1,
        logging_first_step=True,
        save_steps=args.max_steps,
        report_to="none",
        log_level="info",
        max_completion_length=4096,
        max_tool_calling_iterations=args.days * TURN_BUDGET,
        temperature=0.8,
        beta=0.0,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        bf16=False,
        fp16=False,
    )
    peft_config = None
    if not isinstance(model, PeftModel):
        peft_config = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=gym_reward,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        environment_factory=CoachGym,
        callbacks=[MetricsCallback(log)],
    )
    trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    groups = [row for row in REWARD_LOG if row.get("kind") == "group"]
    tied_rate = (sum(row["tied"] for row in groups) / len(groups)) if groups else None
    scored = [row for row in REWARD_LOG if "reward" in row]
    summary = {
        "saved": str(args.output_dir),
        "steps": args.max_steps,
        "users": args.users,
        "days": args.days,
        "reward_events": len(scored),
        "mean_reward": (sum(row["reward"] for row in scored) / len(scored)) if scored else None,
        "tied_group_rate": tied_rate,
    }
    log.write_json("reward_log.json", {"rows": REWARD_LOG, "summary": summary})
    log.write_json("train_summary.json", summary)
    plot_path = write_loss_plot(args.output_dir)
    if plot_path:
        summary["loss_plot"] = str(plot_path)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
