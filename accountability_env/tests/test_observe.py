from accountability_env.garbage import (
    audit_sft_row,
    classify_tool_event,
    episode_garbage,
)
from accountability_env.observe import RunLog, perplexity
from accountability_env.plot_metrics import write_loss_plot
from accountability_env.prepare_balanced_month_sft import action_bucket, balance_rows
from accountability_env.prepare_month_sft import convert
from accountability_env.prepare_sft import tool_call_from_turn


def test_perplexity_is_exp_loss():
    assert perplexity(0.0) == 1.0
    assert round(perplexity(2.5667), 2) == 13.02


def test_run_log_keeps_negative_grpo_loss_without_perplexity(tmp_path):
    log = RunLog(tmp_path)
    log.metric({"step": 1, "loss": -0.12})
    line = (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").strip()
    assert '"loss": -0.12' in line
    assert "perplexity" not in line


def test_run_log_writes_loss_and_perplexity(tmp_path):
    log = RunLog(tmp_path)
    log.metric({"step": 10, "loss": 1.242})
    line = (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").strip()
    assert '"loss": 1.242' in line
    assert '"perplexity":' in line
    plot = tmp_path / "loss.html"
    assert plot.exists()
    html = plot.read_text(encoding="utf-8")
    assert "Train and eval loss by step" in html
    assert write_loss_plot(tmp_path) == plot


def test_sft_audit_rejects_empty_send_and_leaks():
    good = tool_call_from_turn(
        {
            "action": "send",
            "action_arg": "How often do you want a check-in?",
            "prompt": "Day 1 of 30. Leila committed to a gratitude entry today.",
        }
    )
    assert audit_sft_row(good) is None
    empty = tool_call_from_turn(
        {"action": "send", "action_arg": "   ", "prompt": "Day 1 of 30."}
    )
    assert audit_sft_row(empty) == "empty_send"
    leaked = tool_call_from_turn(
        {
            "action": "wait_until_evening",
            "action_arg": "",
            "prompt": "cue_style is gentle",
        }
    )
    assert audit_sft_row(leaked) == "leaked_hidden_label"


def test_live_garbage_flags_no_call_and_rest_day_ping():
    assert classify_tool_event(None, None, "", True) == "no_tool_call"
    assert (
        classify_tool_event("send", {"text": "Journal before 9pm: one sentence."}, "not today", False)
        == "rest_day_ping"
    )
    assert classify_tool_event("inspect", {}, "hidden", True) == "illegal_tool"
    summary = episode_garbage(
        [
            {"garbage": "rest_day_ping"},
            {"garbage": None},
            {"garbage": "no_tool_call"},
        ]
    )
    assert summary["threw_garbage"] is True
    assert summary["garbage_events"] == 2


def test_month_convert_keeps_holdout_and_rest_days():
    turns = [
        {
            "prompt": "Day 2 of 30. Omar committed to a gratitude entry today.",
            "action": "wait_until_evening",
            "action_arg": "",
            "user_id": "U0002",
            "coach": "oracle",
            "day": 2,
            "hidden": {"checkin_day": False},
        },
        {
            "prompt": "Day 1 of 30. Ines committed to a gratitude entry today.",
            "action": "send",
            "action_arg": "How often do you want a check-in?",
            "user_id": "U0901",
            "coach": "ask_then_follow",
            "day": 1,
            "hidden": {"checkin_day": True},
        },
    ]
    train, holdout, summary = convert(turns, seed=0)
    assert len(train) == 1
    assert len(holdout) == 1
    assert train[0]["checkin_day"] is False
    assert summary["train_audit"]["garbage"] == 0
    assert summary["holdout_audit"]["garbage"] == 0


def test_balanced_mix_keeps_asks_and_caps_wait():
    rows = []
    for i in range(5):
        rows.append(
            tool_call_from_turn(
                {
                    "action": "send",
                    "action_arg": "How often do you want a check-in?",
                    "prompt": "Day 1 of 30.",
                }
            )
            | {"user_id": f"U000{i}", "checkin_day": True}
        )
        rows.append(
            tool_call_from_turn(
                {
                    "action": "wait_until_evening",
                    "action_arg": "",
                    "prompt": "Day 2 of 30.",
                }
            )
            | {"user_id": f"U000{i}", "checkin_day": False}
        )
    kept, summary = balance_rows(rows, cap=2, seed=0)
    assert summary["buckets"]["ask_cadence"]["kept"] == 5
    assert summary["buckets"]["wait_rest"]["kept"] == 2
    assert len(kept) == 7
    assert action_bucket(rows[0]) == "ask_cadence"
