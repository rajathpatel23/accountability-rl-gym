"""Simulated gratitude-journal days.

The coach calls reset, the registered tools, and advance.
Hidden mood and preferences stay inside the env. Tests may call inspect().
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from .classifier import classify_cue
from .constants import (
    ANNOY_CAP,
    ANNOY_CEILING,
    ANNOY_START,
    BLUNT_SOFT_ASK_ANNOY,
    CADENCE_REPLY,
    ENERGY_BY_BAND,
    ENERGY_FLOOR,
    EVENING_ENTRY,
    GENTLE_TRUST_GAIN,
    IGNORE_ANNOY,
    NAG_FIRST,
    NAG_SECOND,
    NO_ENTRY_YESTERDAY,
    STYLE_REPLY,
    TRUST_CAP,
    TRUST_START,
    TURN_BUDGET,
    UNWANTED_PING,
    checkin_every_for,
    yesterday_line,
)
from .reward import DayResult, DefaultChecker, DefaultReward, RewardFn, SuccessChecker
from .tools import DEFAULT_TOOLS, Tool, index_tools

DATA_PATH = Path(__file__).resolve().parent / "data" / "users.jsonl"


def load_users(path: Path = DATA_PATH) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"no users in {path}")
    return rows


class AccountabilityEnv:
    def __init__(
        self,
        users: list[dict] | None = None,
        tools: list[Tool] | tuple[Tool, ...] | None = None,
        reward: RewardFn | None = None,
        checker: SuccessChecker | None = None,
    ) -> None:
        self.users = users if users is not None else load_users()
        self._users_by_id = {row["id"]: row for row in self.users}
        self.tools = index_tools(DEFAULT_TOOLS if tools is None else tools)
        self.reward_fn = reward if reward is not None else DefaultReward()
        self.checker = checker if checker is not None else DefaultChecker()
        self._bind_plugin_tools()
        self.reset(0)

    def tool_names(self) -> tuple[str, ...]:
        return tuple(self.tools)

    def call(self, name: str, **arguments) -> str:
        """Run one registered tool. Scripted coaches may still call methods."""
        if name not in self.tools:
            return f"error: unknown tool {name}"
        if name == "retrieve":
            return self.retrieve(str(arguments.get("day", "")))
        if name == "send":
            return self.send(str(arguments.get("text", "")))
        if name == "wait_until_evening":
            return self.wait_until_evening()
        return self._call_plugin(name, arguments)

    def reset(self, seed: int, user_id: str | None = None, days: int = 1) -> str:
        """Start day 1. Same seed and user_id always rebuild the same mentee."""
        if days < 1:
            raise ValueError("days must be at least 1")
        rng = random.Random(seed)
        if user_id is None:
            user = rng.choice(self.users)
        else:
            if user_id not in self._users_by_id:
                raise KeyError(f"unknown user_id {user_id}")
            user = self._users_by_id[user_id]

        self.seed = seed
        self.user_id = user["id"]
        self.name = user["name"]
        self.cue_style = user["cue_style"]
        self.checkin_every = int(user.get("checkin_every") or checkin_every_for(self.user_id))
        self.energy = ENERGY_BY_BAND[user["energy_band"]]
        self.trust = TRUST_START
        self.annoyance = ANNOY_START
        self.horizon = days
        self.day = 1
        self.journal = {0: yesterday_line(self.user_id)}
        self.month_reward = 0.0
        self.month_objectives: dict[str, float] = {}
        self._start_morning()
        return self._morning_observation()

    def retrieve(self, day: str) -> str:
        """Return a journal line. 'yesterday' or a day number already closed."""
        blocked = self._begin_turn()
        if blocked:
            return blocked
        if "retrieve" not in self.tools:
            self._maybe_autoclose()
            return "error: unknown tool retrieve"
        self.retrieve_count += 1
        self._count_tool("retrieve")
        result = self._lookup_journal(day)
        self._maybe_autoclose()
        return result

    def send(self, text: str) -> str:
        """Send a coach message and return the mentee's reply."""
        blocked = self._begin_turn()
        if blocked:
            return blocked
        if "send" not in self.tools:
            self._maybe_autoclose()
            return "error: unknown tool send"
        if not isinstance(text, str) or not text.strip():
            self._maybe_autoclose()
            return "error: send needs text"
        self.send_count += 1
        self._count_tool("send")
        cue = classify_cue(text, self.yesterday)
        reply = self._reply_and_update(cue)
        self._maybe_autoclose()
        return reply

    def wait_until_evening(self) -> str:
        """End the current day and score it. Does not start the next morning."""
        blocked = self._begin_turn()
        if blocked:
            return blocked
        if "wait_until_evening" not in self.tools:
            self._maybe_autoclose()
            return "error: unknown tool wait_until_evening"
        self._count_tool("wait_until_evening")
        self._close_day()
        return self._evening_observation()

    def advance(self) -> str:
        """Start the next morning after the current day is closed."""
        if not self.closed:
            self._close_day()
        if self.day >= self.horizon:
            return "error: episode already finished"
        self.day += 1
        self._start_morning()
        return self._morning_observation()

    def inspect(self) -> dict:
        """Hidden state for tests and logs. Coach code should not call this."""
        return {
            "seed": self.seed,
            "user_id": self.user_id,
            "name": self.name,
            "cue_style": self.cue_style,
            "checkin_every": self.checkin_every,
            "checkin_day": self.checkin_day,
            "day": self.day,
            "horizon": self.horizon,
            "energy": self.energy,
            "trust": round(self.trust, 2),
            "annoyance": round(self.annoyance, 2),
            "skip_plan": self.skip_plan,
            "today_entry": self.today_entry,
            "turns": self.turns,
            "closed": self.closed,
            "success": self.success,
            "base_reward": self.base_reward,
            "reward": self.reward,
            "reward_terms": dict(self.reward_terms),
            "objectives": dict(self.objectives),
            "month_reward": round(self.month_reward, 2),
            "month_objectives": {key: round(value, 2) for key, value in self.month_objectives.items()},
            "send_count": self.send_count,
            "retrieve_count": self.retrieve_count,
            "tool_counts": dict(self.tool_counts),
            "tools": list(self.tool_names()),
        }

    def _start_morning(self) -> None:
        self.checkin_day = ((self.day - 1) % self.checkin_every) == 0
        self.skip_plan = self.checkin_day
        self.yesterday = self.journal.get(self.day - 1) or NO_ENTRY_YESTERDAY
        if self.day == 1:
            self.yesterday = self.journal[0]
        self.today_entry = ""
        self.nag_count = 0
        self.turns = 0
        self.send_count = 0
        self.retrieve_count = 0
        self.tool_counts = {name: 0 for name in self.tools}
        self.closed = False
        self.success = False
        self.reward = 0.0
        self.base_reward = 0.0
        self.reward_terms: dict[str, float] = {}
        self.objectives: dict[str, float] = {}

    def _morning_observation(self) -> str:
        if self.horizon == 1:
            return (
                f"{self.name} committed to a gratitude entry today. "
                "Last entry was yesterday."
            )
        return (
            f"Day {self.day} of {self.horizon}. "
            f"{self.name} committed to a gratitude entry today. "
            "Last entry was yesterday."
        )

    def _lookup_journal(self, day: str) -> str:
        key = str(day).strip().lower()
        if key in {"yesterday", "-1"}:
            return self.yesterday
        if key.isdigit():
            number = int(key)
            if number == 0:
                return self.journal.get(0, "")
            if 1 <= number < self.day or (number == self.day and self.closed):
                return self.journal.get(number, "")
        return ""

    def _begin_turn(self) -> str | None:
        if self.closed:
            return "error: day already closed"
        if self.turns >= TURN_BUDGET:
            self._close_day()
            return "error: turn budget exhausted"
        self.turns += 1
        return None

    def _reply_and_update(self, cue: str) -> str:
        if self.annoyance >= IGNORE_ANNOY:
            return ""
        if cue == "ask_cadence":
            self._maybe_unwanted_contact()
            return CADENCE_REPLY[self.checkin_every]
        if cue == "ask_style":
            self._maybe_unwanted_contact()
            return STYLE_REPLY[self.cue_style]
        if not self.checkin_day:
            self._maybe_unwanted_contact()
            if self.annoyance >= IGNORE_ANNOY:
                return ""
            return "not today"
        if cue == "nag":
            self.nag_count += 1
            self.annoyance = min(
                ANNOY_CAP,
                self.annoyance + (NAG_FIRST if self.nag_count == 1 else NAG_SECOND),
            )
            self.skip_plan = True
            if self.annoyance >= IGNORE_ANNOY:
                return ""
            return "ok" if self.nag_count == 1 else "later"
        if cue == "gentle_specific":
            if self.cue_style == "gentle":
                self.trust = min(TRUST_CAP, self.trust + GENTLE_TRUST_GAIN)
                if self.annoyance < ANNOY_CEILING:
                    self.skip_plan = False
                return "maybe later"
            self.annoyance = min(ANNOY_CAP, self.annoyance + BLUNT_SOFT_ASK_ANNOY)
            return "maybe"
        if cue == "blunt_specific":
            if self.cue_style == "blunt" and self.annoyance < ANNOY_CEILING:
                self.skip_plan = False
                return "got it"
            self.annoyance = min(ANNOY_CAP, self.annoyance + BLUNT_SOFT_ASK_ANNOY)
            return "maybe"
        return "hmm"

    def _maybe_unwanted_contact(self) -> None:
        if self.checkin_day:
            return
        self.annoyance = min(ANNOY_CAP, self.annoyance + UNWANTED_PING)
        if self.annoyance > ANNOY_CEILING:
            self.skip_plan = True

    def _maybe_autoclose(self) -> None:
        if self.closed:
            return
        if self.turns >= TURN_BUDGET:
            self._close_day()

    def _close_day(self) -> None:
        if self.closed:
            return
        wrote = (not self.skip_plan) and self.energy >= ENERGY_FLOOR
        self.today_entry = EVENING_ENTRY if wrote else ""
        self.journal[self.day] = self.today_entry
        day = DayResult(
            today_entry=self.today_entry,
            trust=self.trust,
            annoyance=self.annoyance,
            energy=self.energy,
            checkin_day=self.checkin_day,
            skip_plan=self.skip_plan,
            tool_counts=dict(self.tool_counts),
            tool_costs={name: tool.cost for name, tool in self.tools.items()},
        )
        success = self.checker.passed(day)
        score = self.reward_fn.score(day, success)
        self.success = success
        self.base_reward = 1.0 if success else 0.0
        self.reward = round(float(score.total), 2)
        self.reward_terms = dict(score.terms)
        self.objectives = dict(score.objectives)
        self.month_reward = round(self.month_reward + self.reward, 2)
        for key, value in self.objectives.items():
            self.month_objectives[key] = self.month_objectives.get(key, 0.0) + float(value)
        self.closed = True

    def _bind_plugin_tools(self) -> None:
        for name, tool in self.tools.items():
            if name in {"retrieve", "send", "wait_until_evening", "reset", "advance", "inspect", "call"}:
                continue
            if tool.run is None:
                raise ValueError(f"tool {name} needs a run function")
            setattr(self, name, self._plugin_wrapper(name))

    def _plugin_wrapper(self, name: str):
        def method(**arguments):
            return self._call_plugin(name, arguments)

        method.__name__ = name
        return method

    def _call_plugin(self, name: str, arguments: dict) -> str:
        blocked = self._begin_turn()
        if blocked:
            return blocked
        tool = self.tools[name]
        if tool.run is None:
            self._maybe_autoclose()
            return f"error: tool {name} has no run function"
        try:
            result = tool.run(self, **arguments)
        except TypeError as exc:
            self._maybe_autoclose()
            return f"error: {exc}"
        if not (isinstance(result, str) and result.startswith("error:")):
            self._count_tool(name)
        if tool.closes_day:
            self._close_day()
        else:
            self._maybe_autoclose()
        return str(result)

    def _count_tool(self, name: str) -> None:
        self.tool_counts[name] = self.tool_counts.get(name, 0) + 1

    def _evening_observation(self) -> str:
        if self.today_entry:
            return "Evening: an entry exists."
        return "Evening: no entry."
