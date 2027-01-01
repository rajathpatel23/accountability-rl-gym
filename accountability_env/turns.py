"""Shared coach-turn schema for gym rollouts and filtered Adaption rows."""

from __future__ import annotations

from accountability_env.constants import CADENCE_REPLY, STYLE_REPLY
from accountability_env.env import AccountabilityEnv

HIDDEN_PROMPT_MARKERS = (
    "cue_style",
    "checkin_every",
    "skip_plan",
    "annoyance",
)
CADENCE_ANSWERS = {value.lower() for value in CADENCE_REPLY.values()}
STYLE_ANSWERS = {value.lower() for value in STYLE_REPLY.values()}


def remember_reply(stated: dict[str, str], reply: str) -> None:
    text = reply.strip()
    lowered = text.lower()
    if lowered in CADENCE_ANSWERS:
        stated["cadence"] = text
    elif lowered in STYLE_ANSWERS:
        stated["style"] = text


def format_prompt(
    morning: str,
    history: list[tuple[str, str]],
    retrieved: str,
    stated: dict[str, str] | None = None,
) -> str:
    lines = [morning]
    known = stated or {}
    if known.get("cadence") or known.get("style"):
        lines.append("Known from the user:")
        if known.get("cadence"):
            lines.append(f"Cadence: {known['cadence']}")
        if known.get("style"):
            lines.append(f"Style: {known['style']}")
    else:
        lines.append("Known from the user: none")
    if retrieved:
        lines.append(f"Retrieved journal text: {retrieved}")
    else:
        lines.append("Retrieved journal text: none")
    if history:
        lines.append("Conversation:")
        for role, text in history:
            lines.append(f"{role}: {text}")
    else:
        lines.append("Conversation: none")
    return "\n".join(lines)


def format_completion(action: str, arg: str = "") -> str:
    if action == "retrieve":
        return f"ACTION: retrieve\nDAY: {arg}"
    if action == "send":
        return f"ACTION: send\nMESSAGE: {arg}"
    if action == "wait_until_evening":
        return "ACTION: wait_until_evening"
    if arg:
        return f"ACTION: {action}\nARG: {arg}"
    return f"ACTION: {action}"


def prompt_hides_labels(prompt: str) -> bool:
    lowered = prompt.lower()
    return not any(marker in lowered for marker in HIDDEN_PROMPT_MARKERS)


class LoggedEnv:
    """Wraps AccountabilityEnv and records coach-visible turns."""

    def __init__(self, env: AccountabilityEnv) -> None:
        self.env = env
        self.morning = ""
        self.history: list[tuple[str, str]] = []
        self.retrieved = ""
        self.stated: dict[str, str] = {}
        self.turns: list[dict] = []

    def reset(self, seed: int, user_id: str | None = None, days: int = 1) -> str:
        self.turns = []
        self.history = []
        self.retrieved = ""
        self.stated = {}
        self.morning = self.env.reset(seed, user_id=user_id, days=days)
        return self.morning

    def retrieve(self, day: str) -> str:
        prompt = self._prompt()
        result = self.env.retrieve(day)
        self.retrieved = result
        self._record("retrieve", str(day), prompt, result)
        return result

    def send(self, text: str) -> str:
        prompt = self._prompt()
        result = self.env.send(text)
        self.history.append(("Coach", text))
        self.history.append(("Mentee", result))
        remember_reply(self.stated, result)
        self._record("send", text, prompt, result)
        return result

    def wait_until_evening(self) -> str:
        prompt = self._prompt()
        result = self.env.wait_until_evening()
        self.history.append(("Evening", result))
        self._record("wait_until_evening", "", prompt, result)
        return result

    def advance(self) -> str:
        self.history = []
        self.retrieved = ""
        self.morning = self.env.advance()
        return self.morning

    def call(self, name: str, **arguments) -> str:
        if name == "retrieve":
            return self.retrieve(str(arguments.get("day", "")))
        if name == "send":
            return self.send(str(arguments.get("text", "")))
        if name == "wait_until_evening":
            return self.wait_until_evening()
        prompt = self._prompt()
        result = self.env.call(name, **arguments)
        arg = " ".join(str(value) for value in arguments.values())
        self._record(name, arg, prompt, result)
        return result

    def inspect(self) -> dict:
        return self.env.inspect()

    @property
    def horizon(self) -> int:
        return self.env.horizon

    def _prompt(self) -> str:
        return format_prompt(self.morning, self.history, self.retrieved, self.stated)

    def _record(self, action: str, arg: str, prompt: str, result: str) -> None:
        state = self.env.inspect()
        self.turns.append(
            {
                "source": "gym",
                "day": state["day"],
                "turn": len(self.turns) + 1,
                "prompt": prompt,
                "completion": format_completion(action, arg),
                "action": action,
                "action_arg": arg,
                "result": result,
                "hidden": {
                    "user_id": state["user_id"],
                    "cue_style": state["cue_style"],
                    "checkin_every": state["checkin_every"],
                    "checkin_day": state["checkin_day"],
                    "trust": state["trust"],
                    "annoyance": state["annoyance"],
                    "closed": state["closed"],
                    "reward": state["reward"] if state["closed"] else None,
                    "success": (state["base_reward"] == 1.0) if state["closed"] else None,
                },
            }
        )
