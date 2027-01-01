"""Convert existing 30-day gym turns into tool-call SFT files. Writes new files only."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from accountability_env.filter_adaption import PROTECTED, write_jsonl
from accountability_env.garbage import audit_sft_rows
from accountability_env.gym_api import is_holdout
from accountability_env.prepare_sft import tool_call_from_turn
from accountability_env.turns import prompt_hides_labels

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "data" / "reconciled" / "gym_turns.jsonl"
OUT_DIR = ROOT / "data" / "reconciled"


def load_turns(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def convert(turns: list[dict], seed: int = 0) -> tuple[list[dict], list[dict], dict]:
    train = []
    holdout = []
    for turn in turns:
        if not prompt_hides_labels(turn["prompt"]):
            raise RuntimeError("hidden label leaked into a gym prompt")
        row = tool_call_from_turn(turn) | {
            "user_id": turn["user_id"],
            "coach": turn["coach"],
            "day": turn["day"],
            "checkin_day": turn["hidden"]["checkin_day"],
        }
        if is_holdout(turn["user_id"]):
            holdout.append(row)
        else:
            train.append(row)
    rng = random.Random(seed)
    rng.shuffle(train)
    rng.shuffle(holdout)
    summary = {
        "source_turns": len(turns),
        "train_turns": len(train),
        "holdout_turns": len(holdout),
        "train_users": len({row["user_id"] for row in train}),
        "holdout_users": len({row["user_id"] for row in holdout}),
        "train_rest_days": sum(1 for row in train if row["checkin_day"] is False),
        "holdout_rest_days": sum(1 for row in holdout if row["checkin_day"] is False),
        "train_actions": dict(Counter(row["completion"][0]["tool_calls"][0]["function"]["name"] for row in train)),
        "train_audit": audit_sft_rows(train),
        "holdout_audit": audit_sft_rows(holdout),
        "shuffled_seed": seed,
    }
    return train, holdout, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=SRC)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-name", default="sft_tool_month_train.jsonl")
    parser.add_argument("--holdout-name", default="sft_tool_month_holdout.jsonl")
    parser.add_argument("--summary-name", default="sft_month_summary.json")
    args = parser.parse_args()
    train, holdout, summary = convert(load_turns(args.src), seed=args.seed)
    train_path = args.out_dir / args.train_name
    holdout_path = args.out_dir / args.holdout_name
    summary_path = args.out_dir / args.summary_name
    for path in (train_path, holdout_path, summary_path):
        if path.resolve() in PROTECTED:
            raise ValueError(f"refusing to overwrite original file {path}")
    write_jsonl(train_path, train)
    write_jsonl(holdout_path, holdout)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
