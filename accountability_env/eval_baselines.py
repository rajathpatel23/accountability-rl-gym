"""Run scripted coaches on a fixed set of mentees and print a score table."""

from __future__ import annotations

import argparse
from collections import defaultdict

from accountability_env.coaches import COACHES
from accountability_env.env import AccountabilityEnv, load_users


def pick_mentees(n_each: int) -> list[dict]:
    users = load_users()
    gentle = [u for u in users if u["cue_style"] == "gentle"][:n_each]
    blunt = [u for u in users if u["cue_style"] == "blunt"][:n_each]
    pinned = [u for u in users if u["id"] in {"U0001", "U0002"}]
    seen = {u["id"] for u in pinned}
    rest = [u for u in gentle + blunt if u["id"] not in seen]
    return pinned + rest


def run(n_each: int = 8) -> dict:
    env = AccountabilityEnv()
    mentees = pick_mentees(n_each)
    rows = []
    for coach_name, coach in COACHES.items():
        for user in mentees:
            env.reset(seed=0, user_id=user["id"])
            coach(env)
            state = env.inspect()
            rows.append(
                {
                    "coach": coach_name,
                    "user_id": user["id"],
                    "cue_style": user["cue_style"],
                    "success": state["base_reward"] == 1.0,
                    "reward": state["reward"],
                }
            )
    return {"mentees": len(mentees), "rows": rows}


def summarize(result: dict) -> str:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in result["rows"]:
        grouped[(row["coach"], row["cue_style"])].append(row)
        grouped[(row["coach"], "all")].append(row)

    lines = [
        f"mentees: {result['mentees']}",
        f"{'coach':<16} {'style':<8} {'n':>3} {'success':>8} {'mean_reward':>12}",
    ]
    for coach in COACHES:
        for style in ("gentle", "blunt", "all"):
            chunk = grouped[(coach, style)]
            n = len(chunk)
            success = sum(1 for r in chunk if r["success"]) / n
            mean_reward = sum(r["reward"] for r in chunk) / n
            lines.append(
                f"{coach:<16} {style:<8} {n:>3} {success:>8.2f} {mean_reward:>12.2f}"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-each", type=int, default=8)
    args = parser.parse_args()
    print(summarize(run(args.n_each)))


if __name__ == "__main__":
    main()
