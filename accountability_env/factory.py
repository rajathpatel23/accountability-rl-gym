"""Build a gym from a tool list and a reward object. Defaults match v0."""

from __future__ import annotations

from accountability_env.env import AccountabilityEnv, load_users
from accountability_env.gym_api import CoachGym
from accountability_env.reward import RewardFn, SuccessChecker
from accountability_env.tools import DEFAULT_TOOLS, Tool, index_tools, system_prompt_for


def make_env(
    users: list[dict] | None = None,
    tools: tuple[Tool, ...] | list[Tool] | None = None,
    reward: RewardFn | None = None,
    checker: SuccessChecker | None = None,
) -> AccountabilityEnv:
    return AccountabilityEnv(
        users if users is not None else load_users(),
        tools=tools,
        reward=reward,
        checker=checker,
    )


def make_coach_gym(
    users: list[dict] | None = None,
    tools: tuple[Tool, ...] | list[Tool] | None = None,
    reward: RewardFn | None = None,
    checker: SuccessChecker | None = None,
) -> type[CoachGym]:
    """Return a CoachGym class whose public methods are the tool list.

    TRL reads tools from the class, so extra tools are attached there.
    """
    chosen = tuple(DEFAULT_TOOLS if tools is None else tools)
    index_tools(chosen)

    class BoundCoachGym(CoachGym):
        def __init__(self) -> None:
            super().__init__(users=users, tools=chosen, reward=reward, checker=checker)

    BoundCoachGym.__name__ = "CoachGym"
    BoundCoachGym.__qualname__ = "CoachGym"
    for tool in chosen:
        if tool.name in {"retrieve", "send", "wait_until_evening"}:
            continue
        setattr(BoundCoachGym, tool.name, _plugin_method(tool))
    return BoundCoachGym


def _plugin_method(tool: Tool):
    def method(self: CoachGym, **kwargs):
        result = self._env.call(tool.name, **kwargs)
        self._remember_close()
        return result

    args = ", ".join(f"{name}: str" for name in tool.required)
    method.__name__ = tool.name
    method.__doc__ = tool.description if not args else f"{tool.description}\n\nArgs:\n" + "\n".join(
        f"    {name}: {tool.properties.get(name, {}).get('type', 'string')}" for name in tool.required
    )
    method.__annotations__ = {name: str for name in tool.required}
    method.__annotations__["return"] = str
    return method


def gym_system_prompt(tools: tuple[Tool, ...] | list[Tool] | None = None) -> str:
    return system_prompt_for(tools)
