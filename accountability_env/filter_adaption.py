"""Filter Adaption rows into gym-legal turns. Does not modify the original file."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from accountability_env.classifier import classify_cue
from accountability_env.turns import format_completion

DATA_DIR = Path(__file__).resolve().parent / "data"
ORIGINAL = DATA_DIR / "gratitude_habit_coach.jsonl"
OUT_DIR = DATA_DIR / "reconciled"
PROTECTED = {
    ORIGINAL.resolve(),
    (DATA_DIR / "users.jsonl").resolve(),
    (DATA_DIR / "runs" / "month_trajectories.jsonl").resolve(),
    (DATA_DIR / "runs" / "month_learnings.json").resolve(),
    (DATA_DIR / "runs" / "month_samples.json").resolve(),
}

LEAK_MARKERS = (
    "cue_style",
    "responds well",
    "prefers",
    "history of skipping",
    "often struggles",
)
THERAPY_MARKERS = (
    "cognitive",
    "reframe",
    "distortion",
    "rewire",
    "black and white",
    "catch it, check it",
    "breathwork",
)


def parse_completion(text: str) -> tuple[str | None, str]:
    action = None
    message = ""
    match = re.search(r"^ACTION:\s*(.+)$", text, re.M)
    if match:
        action = match.group(1).strip()
    if action and action.startswith("send MESSAGE:"):
        message = action[len("send MESSAGE:") :].strip()
        action = "send"
    match = re.search(r"^MESSAGE:\s*(.+?)(?:\nQA:|\Z)", text, re.S | re.M)
    if match:
        message = match.group(1).strip()
    if action == "retrieve yesterday":
        action = "retrieve"
    return action, message


def drop_reason(prompt: str, action: str | None, message: str) -> str | None:
    lowered_prompt = prompt.lower()
    lowered_message = message.lower()
    blob = f"{lowered_prompt} {lowered_message}"
    if action not in {"retrieve", "send", "wait_until_evening"}:
        return "bad_action"
    if any(marker in lowered_prompt for marker in LEAK_MARKERS):
        return "leaked_preference"
    if any(marker in blob for marker in THERAPY_MARKERS):
        return "therapy"
    if action == "wait_until_evening" and "evening" in lowered_prompt:
        return "wait_already_evening"
    if action == "send":
        if "evening" in lowered_prompt:
            return "send_after_evening"
        if "three" in lowered_message and any(
            word in lowered_message for word in ("grateful", "gratitude", "things", "graces")
        ):
            return "three_items"
        yesterday = _quoted_journal(prompt)
        cue = classify_cue(message, yesterday)
        if cue not in {"gentle_specific", "blunt_specific", "ask_cadence", "ask_style"}:
            return "classifier_other"
    return None


def _quoted_journal(prompt: str) -> str:
    match = re.search(r'["“]([^"”]{8,})["”]', prompt)
    return match.group(1) if match else ""


def filter_rows(rows: list[dict]) -> tuple[list[dict], Counter]:
    kept = []
    dropped: Counter = Counter()
    for index, row in enumerate(rows, start=1):
        prompt = row["enhanced_prompt"]
        action, message = parse_completion(row["enhanced_completion"])
        reason = drop_reason(prompt, action, message)
        if reason:
            dropped[reason] += 1
            continue
        arg = "yesterday" if action == "retrieve" else message
        kept.append(
            {
                "source": "adaption_filtered",
                "row": index,
                "prompt": prompt,
                "completion": format_completion(action, arg if action != "wait_until_evening" else ""),
                "action": action,
                "action_arg": "" if action == "wait_until_evening" else arg,
                "result": None,
                "hidden": None,
            }
        )
    return kept, dropped


def load_original(path: Path = ORIGINAL) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    if path.resolve() in PROTECTED:
        raise ValueError(f"refusing to overwrite original file {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-path", type=Path, default=ORIGINAL)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    kept, dropped = filter_rows(load_original(args.in_path))
    out_path = args.out_dir / "adaption_filtered.jsonl"
    write_jsonl(out_path, kept)
    summary = {
        "original_rows": len(load_original(args.in_path)),
        "kept": len(kept),
        "dropped": dict(dropped),
        "kept_by_action": dict(Counter(row["action"] for row in kept)),
        "wrote": str(out_path),
    }
    summary_path = args.out_dir / "adaption_filter_summary.json"
    if summary_path.resolve() in PROTECTED:
        raise ValueError(f"refusing to overwrite original file {summary_path}")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
