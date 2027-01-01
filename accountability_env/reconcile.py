"""Build the mixed SFT turn file from gym logs and filtered Adaption rows."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from accountability_env.filter_adaption import OUT_DIR, PROTECTED, filter_rows, load_original, write_jsonl
from accountability_env.log_gym_turns import run as run_gym_turns
from accountability_env.turns import prompt_hides_labels


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def mix(gym_turns: list[dict], adaption_turns: list[dict]) -> list[dict]:
    mixed = []
    for row in gym_turns:
        mixed.append(
            {
                "source": row["source"],
                "prompt": row["prompt"],
                "completion": row["completion"],
                "action": row["action"],
                "coach": row.get("coach"),
                "user_id": row.get("user_id"),
                "day": row.get("day"),
            }
        )
    for row in adaption_turns:
        mixed.append(
            {
                "source": row["source"],
                "prompt": row["prompt"],
                "completion": row["completion"],
                "action": row["action"],
                "coach": None,
                "user_id": None,
                "day": None,
            }
        )
    return mixed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--skip-gym", action="store_true")
    args = parser.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    adaption_kept, dropped = filter_rows(load_original())
    write_jsonl(out_dir / "adaption_filtered.jsonl", adaption_kept)

    gym_path = out_dir / "gym_turns.jsonl"
    if args.skip_gym and gym_path.exists():
        gym_turns = load_jsonl(gym_path)
        gym_summary = {"reused": str(gym_path), "turns": len(gym_turns)}
    else:
        gym_turns, gym_summary = run_gym_turns(n_seeds=args.seeds)
        write_jsonl(gym_path, gym_turns)

    mixed = mix(gym_turns, adaption_kept)
    write_jsonl(out_dir / "sft_turns.jsonl", mixed)

    leaked = sum(1 for row in mixed if not prompt_hides_labels(row["prompt"]))
    summary = {
        "adaption_original_rows": 1000,
        "adaption_kept": len(adaption_kept),
        "adaption_dropped": dict(dropped),
        "gym": gym_summary,
        "sft_turns": len(mixed),
        "sft_by_source": dict(Counter(row["source"] for row in mixed)),
        "sft_by_action": dict(Counter(row["action"] for row in mixed)),
        "prompts_with_hidden_labels": leaked,
        "originals_untouched": [
            "data/gratitude_habit_coach.jsonl",
            "data/runs/month_trajectories.jsonl",
            "data/runs/month_learnings.json",
            "data/runs/month_samples.json",
            "data/users.jsonl",
        ],
        "wrote": [
            str(out_dir / "adaption_filtered.jsonl"),
            str(out_dir / "gym_turns.jsonl"),
            str(out_dir / "sft_turns.jsonl"),
        ],
    }
    summary_path = out_dir / "reconcile_summary.json"
    if summary_path.resolve() in PROTECTED:
        raise ValueError(f"refusing to overwrite original file {summary_path}")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
