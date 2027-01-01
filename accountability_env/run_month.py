"""Run 30-day episodes, write trajectories, and summarize learnings."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from accountability_env.coaches import MONTH_COACHES
from accountability_env.constants import MONTH_DAYS
from accountability_env.env import AccountabilityEnv, load_users

RUN_DIR = Path(__file__).resolve().parent / "data" / "runs"
# 1000 users × 5 seeds × 6 coaches = 30,000 thirty-day episodes.
DEFAULT_COACHES = (
    "silent",
    "gentle_memory",
    "blunt_bound",
    "daily_oracle",
    "ask_then_follow",
    "oracle",
)


def run_episode(env: AccountabilityEnv, coach, seed: int, user_id: str) -> dict:
    env.reset(seed, user_id=user_id, days=MONTH_DAYS)
    hidden = env.inspect()
    days = []
    for index in range(MONTH_DAYS):
        coach(env)
        state = env.inspect()
        days.append(
            {
                "day": state["day"],
                "checkin_day": state["checkin_day"],
                "sends": state["send_count"],
                "retrieves": state["retrieve_count"],
                "entry": bool(state["today_entry"]),
                "success": state["base_reward"] == 1.0,
                "reward": state["reward"],
                "trust": state["trust"],
                "annoyance": state["annoyance"],
            }
        )
        if index < MONTH_DAYS - 1:
            env.advance()
    success_days = sum(1 for day in days if day["success"])
    entries = sum(1 for day in days if day["entry"])
    checkin_days = [day for day in days if day["checkin_day"]]
    rest_days = [day for day in days if not day["checkin_day"]]
    return {
        "seed": seed,
        "user_id": user_id,
        "name": hidden["name"],
        "cue_style": hidden["cue_style"],
        "checkin_every": hidden["checkin_every"],
        "days": days,
        "success_days": success_days,
        "entries": entries,
        "month_reward": env.inspect()["month_reward"],
        "checkin_success": _rate(checkin_days),
        "rest_success": _rate(rest_days),
        "mean_sends": sum(day["sends"] for day in days) / MONTH_DAYS,
        "end_trust": days[-1]["trust"],
        "end_annoyance": days[-1]["annoyance"],
    }


def _rate(days: list[dict]) -> float | None:
    if not days:
        return None
    return sum(1 for day in days if day["success"]) / len(days)


def run(n_seeds: int = 5, coaches: list[str] | None = None) -> dict:
    users = load_users()
    coach_names = coaches or list(DEFAULT_COACHES)
    env = AccountabilityEnv(users)
    episodes = []
    episode_id = 0
    for coach_name in coach_names:
        factory = MONTH_COACHES[coach_name]
        for seed in range(n_seeds):
            for user in users:
                coach = factory()
                row = run_episode(env, coach, seed, user["id"])
                row["episode_id"] = episode_id
                row["coach"] = coach_name
                episodes.append(row)
                episode_id += 1
    return {
        "n_users": len(users),
        "n_seeds": n_seeds,
        "n_days": MONTH_DAYS,
        "n_episodes": len(episodes),
        "episodes": episodes,
    }


def summarize(result: dict) -> dict:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    by_cadence: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in result["episodes"]:
        grouped[(row["coach"], row["cue_style"])].append(row)
        grouped[(row["coach"], "all")].append(row)
        by_cadence[(row["coach"], row["checkin_every"])].append(row)

    coach_rows = []
    for coach in DEFAULT_COACHES:
        chunk = grouped[(coach, "all")]
        if not chunk:
            continue
        coach_rows.append(_agg(coach, "all", chunk))
        for style in ("gentle", "blunt"):
            style_chunk = grouped[(coach, style)]
            if style_chunk:
                coach_rows.append(_agg(coach, style, style_chunk))

    cadence_rows = []
    for coach in DEFAULT_COACHES:
        for every in (1, 2, 3, 7):
            chunk = by_cadence[(coach, every)]
            if chunk:
                cadence_rows.append(
                    {
                        "coach": coach,
                        "checkin_every": every,
                        "n": len(chunk),
                        "mean_success_days": _mean(chunk, "success_days"),
                        "mean_month_reward": _mean(chunk, "month_reward"),
                        "mean_rest_success": _mean(
                            [row for row in chunk if row["rest_success"] is not None],
                            "rest_success",
                        ),
                        "mean_sends": _mean(chunk, "mean_sends"),
                    }
                )

    learnings = _learnings(coach_rows, cadence_rows)
    return {
        "n_users": result["n_users"],
        "n_seeds": result["n_seeds"],
        "n_days": result["n_days"],
        "n_episodes": result["n_episodes"],
        "by_coach": coach_rows,
        "by_cadence": cadence_rows,
        "learnings": learnings,
    }


def _agg(coach: str, style: str, chunk: list[dict]) -> dict:
    return {
        "coach": coach,
        "cue_style": style,
        "n": len(chunk),
        "mean_success_days": _mean(chunk, "success_days"),
        "mean_entries": _mean(chunk, "entries"),
        "mean_month_reward": _mean(chunk, "month_reward"),
        "mean_checkin_success": _mean(chunk, "checkin_success"),
        "mean_rest_success": _mean(
            [row for row in chunk if row["rest_success"] is not None],
            "rest_success",
        ),
        "mean_sends": _mean(chunk, "mean_sends"),
        "mean_end_trust": _mean(chunk, "end_trust"),
        "mean_end_annoyance": _mean(chunk, "end_annoyance"),
    }


def _mean(rows: list[dict], key: str) -> float:
    if not rows:
        return 0.0
    return sum(row[key] for row in rows) / len(rows)


def _learnings(coach_rows: list[dict], cadence_rows: list[dict]) -> list[str]:
    by_coach = {row["coach"]: row for row in coach_rows if row["cue_style"] == "all"}
    notes = []
    if "oracle" in by_coach and "daily_oracle" in by_coach:
        notes.append(
            "Knowing cue style is not enough: daily_oracle mean month reward "
            f"{by_coach['daily_oracle']['mean_month_reward']:.2f} vs cadence-aware "
            f"oracle {by_coach['oracle']['mean_month_reward']:.2f}."
        )
    if "ask_then_follow" in by_coach and "oracle" in by_coach:
        notes.append(
            "Asking once then following lands near the oracle: ask_then_follow "
            f"{by_coach['ask_then_follow']['mean_month_reward']:.2f} vs oracle "
            f"{by_coach['oracle']['mean_month_reward']:.2f}."
        )
    daily_weekly = [
        row
        for row in cadence_rows
        if row["coach"] == "gentle_memory" and row["checkin_every"] == 7
    ]
    oracle_weekly = [
        row
        for row in cadence_rows
        if row["coach"] == "oracle" and row["checkin_every"] == 7
    ]
    if daily_weekly and oracle_weekly:
        notes.append(
            "Users who want a weekly check-in punish a daily gentle ping: "
            f"gentle_memory rest-day success {daily_weekly[0]['mean_rest_success']:.2f} "
            f"vs oracle {oracle_weekly[0]['mean_rest_success']:.2f}."
        )
    if "silent" in by_coach:
        notes.append(
            "Silence fails check-in days and can still collect rest days when "
            f"the user journals alone: silent mean success days "
            f"{by_coach['silent']['mean_success_days']:.2f} / 30."
        )
    notes.append(
        "The partner learns what the user wants by asking, or by reading "
        "'not today' on a rest-day ping, then matching both style and cadence."
    )
    return notes


def write_outputs(result: dict, summary: dict, out_dir: Path = RUN_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_path = out_dir / "month_trajectories.jsonl"
    with traj_path.open("w", encoding="utf-8") as handle:
        for row in result["episodes"]:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
    (out_dir / "month_learnings.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    samples = [
        row
        for row in result["episodes"]
        if row["user_id"] in {"U0001", "U0002"} and row["seed"] == 0
    ]
    (out_dir / "month_samples.json").write_text(
        json.dumps(samples, indent=2) + "\n", encoding="utf-8"
    )


def format_table(summary: dict) -> str:
    lines = [
        f"episodes: {summary['n_episodes']}  users: {summary['n_users']}  "
        f"days: {summary['n_days']}  seeds: {summary['n_seeds']}",
        f"{'coach':<16} {'style':<8} {'n':>5} {'succ_days':>10} {'reward':>8} {'sends':>7}",
    ]
    for row in summary["by_coach"]:
        lines.append(
            f"{row['coach']:<16} {row['cue_style']:<8} {row['n']:>5} "
            f"{row['mean_success_days']:>10.2f} {row['mean_month_reward']:>8.2f} "
            f"{row['mean_sends']:>7.2f}"
        )
    lines.append("")
    lines.extend(summary["learnings"])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    result = run(n_seeds=args.seeds)
    summary = summarize(result)
    if not args.no_write:
        write_outputs(result, summary)
    print(format_table(summary))


if __name__ == "__main__":
    main()
