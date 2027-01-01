"""TRL-facing gym wrapper. Public methods are tools. Hidden state stays private."""

from __future__ import annotations

from accountability_env.env import AccountabilityEnv, load_users
from accountability_env.reward import RewardFn, SuccessChecker
from accountability_env.tools import DEFAULT_SYSTEM_PROMPT, DEFAULT_TOOLS, Tool, system_prompt_for
from accountability_env.turns import format_prompt, remember_reply

SYSTEM_PROMPT = DEFAULT_SYSTEM_PROMPT

HOLD_OUT_PREFIX = 901  # U0901-U1000 stay out of train


def is_holdout(user_id: str) -> bool:
    digits = "".join(ch for ch in user_id if ch.isdigit()) or "0"
    return int(digits) >= HOLD_OUT_PREFIX


class CoachGym:
    """One environment instance per GRPO rollout.

    TRL calls reset(**dataset_row) and treats every public method as a tool.
    inspect, advance, and reward helpers stay private so they cannot leak.
    wait_until_evening closes the day. If more days remain, it also starts the
    next morning and returns that observation, with spoken answers kept in view.
    """

    def __init__(
        self,
        users: list[dict] | None = None,
        tools: list[Tool] | tuple[Tool, ...] | None = None,
        reward: RewardFn | None = None,
        checker: SuccessChecker | None = None,
    ) -> None:
        chosen = DEFAULT_TOOLS if tools is None else tools
        self._env = AccountabilityEnv(
            users if users is not None else load_users(),
            tools=chosen,
            reward=reward,
            checker=checker,
        )
        self._system_prompt = system_prompt_for(chosen)
        self._bind_plugin_tools()
        self._clear_view()

    def reset(
        self,
        seed: int = 0,
        user_id: str | None = None,
        days: int = 1,
        prompt=None,
        **kwargs,
    ) -> str:
        del prompt, kwargs
        self._clear_view()
        self.morning = self._env.reset(int(seed), user_id=user_id, days=int(days))
        return self._prompt()

    def retrieve(self, day: str) -> str:
        """Return journal text for yesterday or a closed day number.

        Args:
            day: `yesterday` or a closed day number as text.
        """
        result = self._env.retrieve(str(day))
        if not str(result).startswith("error:"):
            self.retrieved = result
        self._remember_close()
        return result

    def send(self, text: str) -> str:
        """Send one coach message and return the mentee reply.

        Args:
            text: The coach message to send.
        """
        result = self._env.send(text)
        self.history.append(("Coach", text))
        self.history.append(("Mentee", result))
        remember_reply(self.stated, str(result))
        self._remember_close()
        return result

    def wait_until_evening(self) -> str:
        """Close the current day. Later days start the next morning."""
        if self._env.closed and self._env.day < self._env.horizon:
            return self._advance_morning()
        result = self._env.wait_until_evening()
        self._remember_close()
        if (
            not str(result).startswith("error:")
            and self._env.closed
            and self._env.day < self._env.horizon
        ):
            return f"{result}\n{self._advance_morning()}"
        return result

    def _prompt(self) -> str:
        return format_prompt(self.morning, self.history, self.retrieved, self.stated)

    def _advance_morning(self) -> str:
        self.morning = self._env.advance()
        self.history = []
        self.retrieved = ""
        return self._prompt()

    def _remember_close(self) -> None:
        if self._env.closed:
            self._closed_state = self._env.inspect()

    def _force_score(self) -> float:
        if not self._env.closed:
            self._env._close_day()
            self._remember_close()
        if self._env.horizon > 1:
            return float(self._env.inspect()["month_reward"])
        return float(self._env.inspect()["reward"])

    def _objectives(self) -> dict[str, float]:
        state = self._closed_state or self._env.inspect()
        if self._env.horizon > 1:
            return dict(state.get("month_objectives") or {})
        return dict(state.get("objectives") or {})

    def _inspect(self) -> dict:
        return self._env.inspect()

    def _tool_names(self) -> tuple[str, ...]:
        return self._env.tool_names()

    def _tool_schemas(self) -> list[dict]:
        return [tool.schema() for tool in self._env.tools.values()]

    def _bind_plugin_tools(self) -> None:
        for name, tool in self._env.tools.items():
            if name in {"retrieve", "send", "wait_until_evening"}:
                continue
            setattr(self, name, self._plugin_wrapper(tool))

    def _plugin_wrapper(self, tool: Tool):
        def method(**kwargs):
            result = self._env.call(tool.name, **kwargs)
            self._remember_close()
            return result

        method.__name__ = tool.name
        method.__doc__ = tool.description
        return method

    def _clear_view(self) -> None:
        self.morning = ""
        self.history: list[tuple[str, str]] = []
        self.retrieved = ""
        self.stated: dict[str, str] = {}
        self._closed_state: dict | None = None
