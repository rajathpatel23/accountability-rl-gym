"""Catch garbage in SFT rows and in live coach rollouts."""

from __future__ import annotations

from accountability_env.tools import DEFAULT_TOOL_NAMES
from accountability_env.turns import prompt_hides_labels

LEGAL_TOOLS = set(DEFAULT_TOOL_NAMES)


def audit_sft_row(row: dict, legal_tools: set[str] | None = None) -> str | None:
    prompt = row.get("prompt")
    completion = row.get("completion")
    if not prompt or not completion:
        return "missing_prompt_or_completion"
    prompt_text = _prompt_text(prompt)
    if not prompt_hides_labels(prompt_text):
        return "leaked_hidden_label"
    try:
        call = completion[0]["tool_calls"][0]["function"]
    except (KeyError, IndexError, TypeError):
        return "missing_tool_call"
    name = call.get("name")
    arguments = call.get("arguments") or {}
    allowed = LEGAL_TOOLS if legal_tools is None else legal_tools
    if name not in allowed:
        return "illegal_tool"
    if name == "send" and not str(arguments.get("text") or "").strip():
        return "empty_send"
    if name == "retrieve" and not str(arguments.get("day") or "").strip():
        return "empty_retrieve"
    return None


def audit_sft_rows(rows: list[dict], legal_tools: set[str] | None = None) -> dict:
    reasons: dict[str, int] = {}
    bad = 0
    for row in rows:
        reason = audit_sft_row(row, legal_tools=legal_tools)
        if reason:
            bad += 1
            reasons[reason] = reasons.get(reason, 0) + 1
    return {"n": len(rows), "garbage": bad, "reasons": reasons}


def classify_tool_event(
    name: str | None,
    arguments: dict | None,
    result: str,
    checkin_day: bool,
    legal_tools: set[str] | None = None,
) -> str | None:
    if not name:
        return "no_tool_call"
    allowed = LEGAL_TOOLS if legal_tools is None else legal_tools
    if name not in allowed:
        return "illegal_tool"
    arguments = arguments or {}
    if name == "send" and not str(arguments.get("text") or "").strip():
        return "empty_send"
    if name == "retrieve" and not str(arguments.get("day") or "").strip():
        return "empty_retrieve"
    if isinstance(result, str) and result.startswith("error:"):
        return "tool_error"
    if name == "send" and not checkin_day:
        return "rest_day_ping"
    return None


def episode_garbage(events: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for event in events:
        reason = event.get("garbage")
        if reason:
            counts[reason] = counts.get(reason, 0) + 1
    return {
        "garbage_events": sum(counts.values()),
        "reasons": counts,
        "threw_garbage": bool(counts),
    }


def _prompt_text(prompt) -> str:
    if isinstance(prompt, str):
        return prompt
    parts = []
    for message in prompt:
        if isinstance(message, dict):
            parts.append(str(message.get("content") or ""))
        else:
            parts.append(str(message))
    return "\n".join(parts)
