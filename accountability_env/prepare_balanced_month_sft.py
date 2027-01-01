"""Balance 30-day SFT turns so rare coach actions are not drowned by wait.

Writes new files only. Does not change the original month SFT files.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from accountability_env.filter_adaption import PROTECTED, write_jsonl
from accountability_env.garbage import audit_sft_rows

ROOT = Path(__file__).resolve().parent
TRAIN_SRC = ROOT / "data" / "reconciled" / "sft_tool_month_train.jsonl"
HOLD_SRC = ROOT / "data" / "reconciled" / "sft_tool_month_holdout.jsonl"
OUT_DIR = ROOT / "data" / "reconciled"
KEEP_ALL = {"ask_cadence", "ask_style"}
DEFAULT_CAP = 900
DEFAULT_HOLD_CAP = 100


def load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def action_bucket(row: dict) -> str:
    call = row["completion"][0]["tool_calls"][0]["function"]
    name = call["name"]
    arguments = call.get("arguments") or {}
    text = str(arguments.get("text") or "")
    if name == "wait_until_evening":
        return "wait_rest" if row.get("checkin_day") is False else "wait_checkin"
    if name == "retrieve":
        return "retrieve"
    if text.startswith("How often"):
        return "ask_cadence"
    if "soft reminder" in text:
        return "ask_style"
    if text.startswith("Yesterday you wrote"):
        return "gentle_send"
    if text.startswith("Journal before 9pm"):
        return "blunt_send"
    if "two minutes" in text:
        return "evening_nudge"
    return "other_send"


def balance_rows(rows: list[dict], cap: int, seed: int = 0) -> tuple[list[dict], dict]:
    buckets: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        buckets[action_bucket(row)].append(row)
    rng = random.Random(seed)
    kept = []
    counts = {}
    for name, chunk in sorted(buckets.items()):
        rng.shuffle(chunk)
        take = chunk if name in KEEP_ALL else chunk[:cap]
        kept.extend(take)
        counts[name] = {"available": len(chunk), "kept": len(take)}
    rng.shuffle(kept)
    summary = {
        "source_rows": len(rows),
        "kept_rows": len(kept),
        "users": len({row["user_id"] for row in kept}),
        "rest_days": sum(1 for row in kept if row.get("checkin_day") is False),
        "buckets": counts,
        "actions": dict(
            Counter(row["completion"][0]["tool_calls"][0]["function"]["name"] for row in kept)
        ),
        "audit": audit_sft_rows(kept),
        "cap": cap,
        "seed": seed,
    }
    return kept, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-src", type=Path, default=TRAIN_SRC)
    parser.add_argument("--hold-src", type=Path, default=HOLD_SRC)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--cap", type=int, default=DEFAULT_CAP)
    parser.add_argument("--hold-cap", type=int, default=DEFAULT_HOLD_CAP)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-name", default="sft_tool_month_balanced_train.jsonl")
    parser.add_argument("--holdout-name", default="sft_tool_month_balanced_holdout.jsonl")
    parser.add_argument("--summary-name", default="sft_month_balanced_summary.json")
    args = parser.parse_args()

    train, train_summary = balance_rows(load_rows(args.train_src), cap=args.cap, seed=args.seed)
    holdout, hold_summary = balance_rows(
        load_rows(args.hold_src), cap=args.hold_cap, seed=args.seed
    )
    train_path = args.out_dir / args.train_name
    hold_path = args.out_dir / args.holdout_name
    summary_path = args.out_dir / args.summary_name
    for path in (train_path, hold_path, summary_path):
        if path.resolve() in PROTECTED:
            raise ValueError(f"refusing to overwrite original file {path}")
    summary = {"train": train_summary, "holdout": hold_summary}
    write_jsonl(train_path, train)
    write_jsonl(hold_path, holdout)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
