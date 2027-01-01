"""Training and eval logs. Loss, perplexity, and garbage live in one JSONL."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

from transformers import TrainerCallback

from accountability_env.plot_metrics import write_loss_plot


def perplexity(loss: float) -> float:
    if loss < 0:
        raise ValueError("loss must be non-negative")
    return math.exp(min(loss, 20.0))


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class RunLog:
    """Append-only metrics for one train or eval run."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.events_path = self.run_dir / "events.jsonl"

    def metric(self, row: dict) -> None:
        payload = {"ts": utc_now(), **row}
        if "loss" in payload and "perplexity" not in payload:
            loss = float(payload["loss"])
            if loss >= 0:
                payload["perplexity"] = round(perplexity(loss), 4)
        if "eval_loss" in payload and "eval_perplexity" not in payload:
            eval_loss = float(payload["eval_loss"])
            if eval_loss >= 0:
                payload["eval_perplexity"] = round(perplexity(eval_loss), 4)
        self._append(self.metrics_path, payload)
        bits = [f"{key}={payload[key]}" for key in payload if key != "ts"]
        print("metric " + " ".join(str(bit) for bit in bits), flush=True)
        write_loss_plot(self.run_dir)

    def event(self, kind: str, **fields) -> None:
        self._append(self.events_path, {"ts": utc_now(), "kind": kind, **fields})

    def write_json(self, name: str, payload: dict) -> Path:
        path = self.run_dir / name
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return path

    def _append(self, path: Path, row: dict) -> None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


class MetricsCallback(TrainerCallback):
    """Write every trainer log line, including perplexity, to the run directory."""

    def __init__(self, run_log: RunLog) -> None:
        self.run_log = run_log

    def on_log(self, args, state, control, logs=None, **kwargs):
        del args, control, kwargs
        if not logs:
            return
        row = {"step": state.global_step, **{k: v for k, v in logs.items() if k != "total_flos"}}
        self.run_log.metric(row)
