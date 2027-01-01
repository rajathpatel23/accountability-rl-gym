"""Score a coach in the live gym. Holdout users, 30-day episodes, garbage gates."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from accountability_env.coaches import MONTH_COACHES
from accountability_env.constants import MONTH_DAYS
from accountability_env.env import AccountabilityEnv, load_users
from accountability_env.garbage import audit_sft_rows
from accountability_env.gym_api import is_holdout
from accountability_env.observe import RunLog
from accountability_env.policy import run_model_episode
from accountability_env.run_month import run_episode
from accountability_env.train_sft import MODEL_NAME

ROOT = Path(__file__).resolve().parent
DEFAULT_BASELINES = ("oracle", "ask_then_follow", "daily_oracle", "silent")


def load_policy(adapter: Path | None):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, local_files_only=True, dtype=torch.float32
    )
    if adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)
    model.eval()
    return model, tokenizer


def pick_users(split: str, limit: int) -> list[dict]:
    users = load_users()
    if split == "holdout":
        users = [user for user in users if is_holdout(user["id"])]
    elif split == "train":
        users = [user for user in users if not is_holdout(user["id"])]
    pinned = [user for user in users if user["id"] in {"U0001", "U0002", "U0901", "U0902"}]
    rest = [user for user in users if user["id"] not in {row["id"] for row in pinned}]
    chosen = [user for user in pinned if user in users] + rest
    return chosen[:limit]


def score_scripted(name: str, users: list[dict], days: int) -> dict:
    env = AccountabilityEnv()
    factory = MONTH_COACHES[name]
    rows = []
    for user in users:
        coach = factory()
        if days == 1:
            env.reset(0, user_id=user["id"], days=1)
            coach(env)
            state = env.inspect()
            rows.append(
                {
                    "user_id": user["id"],
                    "cue_style": state["cue_style"],
                    "checkin_every": state["checkin_every"],
                    "success_days": 1 if state["base_reward"] == 1.0 else 0,
                    "month_reward": state["reward"],
                    "checkin_success": 1.0 if state["checkin_day"] and state["base_reward"] == 1.0 else 0.0,
                    "rest_success": None
                    if state["checkin_day"]
                    else (1.0 if state["base_reward"] == 1.0 else 0.0),
                    "garbage": {"garbage_events": 0, "reasons": {}, "threw_garbage": False},
                }
            )
        else:
            episode = run_episode(env, coach, 0, user["id"])
            rows.append(episode)
    return summarize_rows(name, rows, days)


def summarize_rows(name: str, rows: list[dict], days: int) -> dict:
    n = len(rows)
    rest_rows = [row for row in rows if row.get("rest_success") is not None]
    garbage_events = sum(row.get("garbage", {}).get("garbage_events", 0) for row in rows)
    thrown = sum(1 for row in rows if row.get("garbage", {}).get("threw_garbage"))
    by_cadence = defaultdict(list)
    by_style = defaultdict(list)
    for row in rows:
        by_cadence[row["checkin_every"]].append(row)
        by_style[row["cue_style"]].append(row)
    return {
        "coach": name,
        "n": n,
        "days": days,
        "mean_success_days": _mean(rows, "success_days"),
        "mean_reward": _mean(rows, "month_reward"),
        "mean_checkin_success": _mean(rows, "checkin_success"),
        "mean_rest_success": _mean(rest_rows, "rest_success") if rest_rows else None,
        "garbage_events": garbage_events,
        "episodes_with_garbage": thrown,
        "garbage_rate": thrown / n if n else 0.0,
        "by_cadence": {
            str(every): {
                "n": len(chunk),
                "mean_success_days": _mean(chunk, "success_days"),
                "mean_rest_success": (
                    _mean(
                        [row for row in chunk if row.get("rest_success") is not None],
                        "rest_success",
                    )
                    if any(row.get("rest_success") is not None for row in chunk)
                    else None
                ),
            }
            for every, chunk in sorted(by_cadence.items())
        },
        "by_style": {
            style: {
                "n": len(chunk),
                "mean_success_days": _mean(chunk, "success_days"),
            }
            for style, chunk in sorted(by_style.items())
        },
        "rows": rows,
    }


def load_sft_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _mean(rows: list[dict], key: str) -> float:
    if not rows:
        return 0.0
    return sum(float(row[key]) for row in rows) / len(rows)


def slim(report: dict) -> dict:
    def drop_rows(block: dict) -> dict:
        return {key: value for key, value in block.items() if key != "rows"}

    return {
        "split": report["split"],
        "n": report["n"],
        "days": report["days"],
        "data_audit": report["data_audit"],
        "scripted": [drop_rows(row) for row in report["scripted"]],
        "model": drop_rows(report["model"]) if report.get("model") else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--split", default="holdout")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--days", type=int, default=MONTH_DAYS)
    parser.add_argument("--skip-model", action="store_true")
    parser.add_argument(
        "--sft-path",
        type=Path,
        default=ROOT / "data" / "reconciled" / "sft_tool_day1_holdout.jsonl",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "eval_month")
    parser.add_argument("--with-tools", action="store_true")
    args = parser.parse_args()

    log = RunLog(args.out_dir)
    users = pick_users(args.split, args.limit)
    data_audit = audit_sft_rows(load_sft_rows(args.sft_path)) if args.sft_path.exists() else None
    report = {
        "split": args.split,
        "n": len(users),
        "days": args.days,
        "data_audit": data_audit,
        "scripted": [score_scripted(name, users, args.days) for name in DEFAULT_BASELINES],
        "model": None,
    }
    log.event("eval_start", split=args.split, n=len(users), days=args.days, adapter=str(args.adapter))
    if data_audit:
        log.metric({"kind": "data_audit", **data_audit})

    if not args.skip_model:
        model, tokenizer = load_policy(args.adapter)
        model_rows = []
        for user in users:
            episode = run_model_episode(
                model,
                tokenizer,
                user["id"],
                seed=0,
                days=args.days,
                with_tools=args.with_tools,
            )
            model_rows.append(episode)
            log.event(
                "episode",
                user_id=user["id"],
                success_days=episode["success_days"],
                rest_success=episode["rest_success"],
                garbage=episode["garbage"],
            )
        report["model"] = summarize_rows(
            str(args.adapter) if args.adapter else "base", model_rows, args.days
        )
        log.metric(
            {
                "kind": "model_eval",
                "mean_success_days": report["model"]["mean_success_days"],
                "mean_reward": report["model"]["mean_reward"],
                "mean_rest_success": report["model"]["mean_rest_success"],
                "garbage_rate": report["model"]["garbage_rate"],
                "garbage_events": report["model"]["garbage_events"],
            }
        )

    log.write_json("eval.json", report)
    print(json.dumps(slim(report), indent=2))


if __name__ == "__main__":
    main()
