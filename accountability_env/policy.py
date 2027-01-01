"""Run a local coach model in the live gym with tool calls."""

from __future__ import annotations

import json
import re
from typing import Any

from accountability_env.constants import MONTH_DAYS, TURN_BUDGET
from accountability_env.garbage import classify_tool_event, episode_garbage
from accountability_env.gym_api import SYSTEM_PROMPT, CoachGym
from accountability_env.tools import tool_schemas

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse_tool_calls(text: str) -> list[dict]:
    calls = []
    for match in TOOL_CALL_RE.finditer(text):
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        name = payload.get("name")
        arguments = payload.get("arguments") or {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {}
        if name:
            calls.append({"name": name, "arguments": arguments})
    return calls


def run_model_day(
    model,
    tokenizer,
    user_id: str,
    seed: int = 0,
    days: int = 1,
    max_turns: int = 6,
    with_tools: bool = False,
) -> dict:
    episode = run_model_episode(
        model,
        tokenizer,
        user_id,
        seed=seed,
        days=days,
        max_turns=max_turns,
        with_tools=with_tools,
    )
    day = episode["days"][0]
    return {
        "user_id": user_id,
        "reward": day["reward"],
        "success": day["success"],
        "tools": day["tools"],
        "closed": day["closed"],
        "cue_style": episode["cue_style"],
        "checkin_every": episode["checkin_every"],
        "garbage": episode["garbage"],
    }


def run_model_episode(
    model,
    tokenizer,
    user_id: str,
    seed: int = 0,
    days: int = MONTH_DAYS,
    max_turns: int = TURN_BUDGET,
    with_tools: bool = False,
) -> dict:
    env = CoachGym()
    env.reset(seed=seed, user_id=user_id, days=days)
    day_rows = []
    events = []
    for index in range(days):
        tools_used = []
        day_number = env._inspect()["day"]
        for _ in range(max_turns):
            observation = env._prompt()
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": getattr(env, "_system_prompt", SYSTEM_PROMPT)},
                {"role": "user", "content": observation},
            ]
            text = _generate(model, tokenizer, messages, with_tools=with_tools)
            calls = parse_tool_calls(text)
            state_before = env._inspect()
            if not calls:
                garbage = classify_tool_event(
                None, None, "", state_before["checkin_day"], legal_tools=set(env._tool_names())
            )
                events.append(
                    {
                        "day": state_before["day"],
                        "prompt": observation,
                        "raw": text,
                        "garbage": garbage,
                    }
                )
                break
            call = calls[0]
            name = call["name"]
            arguments = call["arguments"]
            method = getattr(env, name, None)
            if name.startswith("_") or method is None:
                result = f"error: unknown tool {name}"
            else:
                try:
                    result = method(**arguments)
                except TypeError as exc:
                    result = f"error: {exc}"
            garbage = classify_tool_event(
                name,
                arguments,
                str(result),
                state_before["checkin_day"],
                legal_tools=set(env._tool_names()),
            )
            event = {
                "day": state_before["day"],
                "prompt": observation,
                "name": name,
                "arguments": arguments,
                "result": result,
                "raw": text,
                "garbage": garbage,
            }
            tools_used.append(event)
            events.append(event)
            closed = env._closed_state
            if name == "wait_until_evening" or (closed and closed["day"] == day_number):
                break
        state = env._closed_state
        if state is None or state["day"] != day_number:
            env._force_score()
            events.append(
                {
                    "day": day_number,
                    "garbage": "unclosed_day",
                    "result": "forced close",
                }
            )
            state = env._closed_state or env._inspect()
        day_rows.append(
            {
                "day": state["day"],
                "checkin_day": state["checkin_day"],
                "success": state["base_reward"] == 1.0,
                "reward": state["reward"],
                "sends": state["send_count"],
                "retrieves": state["retrieve_count"],
                "closed": state["closed"],
                "tools": tools_used,
            }
        )
        env._closed_state = None
        if index < days - 1 and env._inspect()["day"] == day_number:
            env._advance_morning()
    hidden = env._inspect()
    garbage = episode_garbage(events)
    return {
        "user_id": user_id,
        "seed": seed,
        "days": day_rows,
        "success_days": sum(1 for day in day_rows if day["success"]),
        "month_reward": hidden["month_reward"] if days > 1 else day_rows[0]["reward"],
        "checkin_success": _rate([day for day in day_rows if day["checkin_day"]]),
        "rest_success": _rate([day for day in day_rows if not day["checkin_day"]]),
        "cue_style": hidden["cue_style"],
        "checkin_every": hidden["checkin_every"],
        "garbage": garbage,
        "events": events,
    }


def _generate(model, tokenizer, messages: list[dict[str, Any]], with_tools: bool = False) -> str:
    # Match the template the adapter was trained on. GRPO always injects tools.
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if with_tools:
        kwargs["tools"] = tool_schemas()
    prompt = tokenizer.apply_chat_template(messages, **kwargs)
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    output = model.generate(
        **inputs,
        max_new_tokens=128,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=False)


def _rate(days: list[dict]) -> float | None:
    if not days:
        return None
    return sum(1 for day in days if day["success"]) / len(days)


def _tool_schemas() -> list[dict]:
    return tool_schemas()
