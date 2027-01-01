"""Build 1-day tool-call SFT rows. Writes new files only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from accountability_env.coaches import MONTH_COACHES
from accountability_env.env import AccountabilityEnv, load_users
from accountability_env.filter_adaption import PROTECTED, write_jsonl
from accountability_env.gym_api import SYSTEM_PROMPT, is_holdout
from accountability_env.turns import LoggedEnv, prompt_hides_labels

OUT_DIR = Path(__file__).resolve().parent / "data" / "reconciled"
GOLD_COACHES = ("ask_then_follow", "oracle")


def tool_call_from_turn(turn: dict) -> dict:
    action = turn["action"]
    arg = turn.get("action_arg") or ""
    if action == "retrieve":
        arguments = {"day": arg or "yesterday"}
        name = "retrieve"
    elif action == "send":
        arguments = {"text": arg}
        name = "send"
    elif action == "wait_until_evening":
        arguments = {}
        name = "wait_until_evening"
    else:
        arguments = dict(turn.get("action_args") or {})
        if not arguments and arg:
            arguments = {"arg": arg}
        name = action
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": turn["prompt"]},
        ],
        "completion": [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {"name": name, "arguments": arguments},
                    }
                ],
            }
        ],
    }


def log_day1(users: list[dict], coaches: tuple[str, ...] = GOLD_COACHES) -> list[dict]:
    env = AccountabilityEnv(users)
    logged = LoggedEnv(env)
    rows = []
    episode_id = 0
    for coach_name in coaches:
        factory = MONTH_COACHES[coach_name]
        for user in users:
            coach = factory()
            logged.reset(0, user_id=user["id"], days=1)
            coach(logged)
            for turn in logged.turns:
                if not prompt_hides_labels(turn["prompt"]):
                    raise RuntimeError("hidden label leaked into a gym prompt")
                row = dict(turn)
                row["episode_id"] = episode_id
                row["seed"] = 0
                row["user_id"] = user["id"]
                row["coach"] = coach_name
                row["split"] = "holdout" if is_holdout(user["id"]) else "train"
                rows.append(row)
            episode_id += 1
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    users = load_users()
    turns = log_day1(users)
    train_turns = [row for row in turns if row["split"] == "train"]
    holdout_turns = [row for row in turns if row["split"] == "holdout"]
    sft_train = [tool_call_from_turn(row) | {"user_id": row["user_id"], "coach": row["coach"]} for row in train_turns]
    sft_holdout = [tool_call_from_turn(row) | {"user_id": row["user_id"], "coach": row["coach"]} for row in holdout_turns]

    write_jsonl(args.out_dir / "gym_turns_day1.jsonl", turns)
    write_jsonl(args.out_dir / "sft_tool_day1_train.jsonl", sft_train)
    write_jsonl(args.out_dir / "sft_tool_day1_holdout.jsonl", sft_holdout)
    summary = {
        "day1_turns": len(turns),
        "train_turns": len(train_turns),
        "holdout_turns": len(holdout_turns),
        "train_users": len({row["user_id"] for row in train_turns}),
        "holdout_users": len({row["user_id"] for row in holdout_turns}),
    }
    summary_path = args.out_dir / "sft_day1_summary.json"
    if summary_path.resolve() in PROTECTED:
        raise ValueError(f"refusing to overwrite original file {summary_path}")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
