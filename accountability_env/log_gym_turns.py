"""Re-roll gold coaches and write full turn logs. Does not touch original trajectories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from accountability_env.coaches import MONTH_COACHES
from accountability_env.constants import MONTH_DAYS
from accountability_env.env import AccountabilityEnv, load_users
from accountability_env.filter_adaption import PROTECTED, write_jsonl
from accountability_env.turns import LoggedEnv, prompt_hides_labels

OUT_DIR = Path(__file__).resolve().parent / "data" / "reconciled"
GOLD_COACHES = ("ask_then_follow", "oracle")


def run(n_seeds: int = 1, coaches: tuple[str, ...] = GOLD_COACHES) -> tuple[list[dict], dict]:
    users = load_users()
    env = AccountabilityEnv(users)
    logged = LoggedEnv(env)
    turns: list[dict] = []
    episode_id = 0
    leaked = 0
    success_days = 0
    episodes = 0
    for coach_name in coaches:
        factory = MONTH_COACHES[coach_name]
        for seed in range(n_seeds):
            for user in users:
                coach = factory()
                logged.reset(seed, user_id=user["id"], days=MONTH_DAYS)
                for index in range(MONTH_DAYS):
                    coach(logged)
                    if index < MONTH_DAYS - 1:
                        logged.advance()
                for turn in logged.turns:
                    if not prompt_hides_labels(turn["prompt"]):
                        leaked += 1
                    row = dict(turn)
                    row["episode_id"] = episode_id
                    row["seed"] = seed
                    row["user_id"] = user["id"]
                    row["coach"] = coach_name
                    turns.append(row)
                    if turn["hidden"]["success"]:
                        success_days += 1
                episodes += 1
                episode_id += 1
    summary = {
        "n_users": len(users),
        "n_seeds": n_seeds,
        "coaches": list(coaches),
        "episodes": episodes,
        "turns": len(turns),
        "success_day_closes": success_days,
        "prompts_with_hidden_labels": leaked,
    }
    return turns, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--coaches", default="ask_then_follow,oracle")
    parser.add_argument("--turns-name", default="gym_turns.jsonl")
    parser.add_argument("--summary-name", default="gym_turns_summary.json")
    args = parser.parse_args()
    coaches = tuple(name.strip() for name in args.coaches.split(",") if name.strip())
    turns, summary = run(n_seeds=args.seeds, coaches=coaches)
    out_path = args.out_dir / args.turns_name
    write_jsonl(out_path, turns)
    summary["wrote"] = str(out_path)
    summary_path = args.out_dir / args.summary_name
    if summary_path.resolve() in PROTECTED:
        raise ValueError(f"refusing to overwrite original file {summary_path}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
