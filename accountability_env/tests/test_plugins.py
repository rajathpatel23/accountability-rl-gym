from accountability_env.factory import make_coach_gym, make_env
from accountability_env.reward import DayResult, DefaultChecker, Score
from accountability_env.tools import DEFAULT_TOOLS, Tool, system_prompt_for, tool_schemas


def peek_day(env) -> str:
    return str(env.day)


PEEK = Tool(
    name="peek_day",
    description="Return the current day number.",
    run=peek_day,
)


class EntryOnlyReward:
    """Training total ignores trust. Checker still decides success."""

    def score(self, day: DayResult, success: bool) -> Score:
        total = 1.0 if day.today_entry else 0.0
        return Score(
            success=success,
            total=total,
            terms={"entry": total},
            objectives={"entry": total, "success": 1.0 if success else 0.0},
        )


def test_default_reward_keeps_v0_total_and_splits_objectives():
    env = make_env()
    env.reset(11, user_id="U0002")
    env.send("Journal before 9pm: one sentence.")
    env.wait_until_evening()
    state = env.inspect()
    assert state["success"] is True
    assert state["reward"] == 0.98
    assert state["reward_terms"]["success"] == 1.0
    assert state["reward_terms"]["send_cost"] == -0.02
    assert state["objectives"]["entry"] == 1.0
    assert state["objectives"]["trust"] == 0.6
    assert state["objectives"]["tool_cost"] == -0.02


def test_custom_reward_can_change_total_without_changing_success():
    env = make_env(reward=EntryOnlyReward())
    env.reset(7, user_id="U0001")
    env.wait_until_evening()
    state = env.inspect()
    assert state["success"] is False
    assert DefaultChecker().passed(
        DayResult(
            today_entry=state["today_entry"],
            trust=state["trust"],
            annoyance=state["annoyance"],
            energy=state["energy"],
            checkin_day=state["checkin_day"],
            skip_plan=state["skip_plan"],
            tool_counts=state["tool_counts"],
            tool_costs={},
        )
    ) is False
    assert state["reward"] == 0.0
    env.reset(11, user_id="U0002")
    env.send("Journal before 9pm: one sentence.")
    env.wait_until_evening()
    state = env.inspect()
    assert state["success"] is True
    assert state["reward"] == 1.0


def test_added_tool_reaches_env_gym_schemas_and_prompt():
    tools = DEFAULT_TOOLS + (PEEK,)
    env = make_env(tools=tools)
    env.reset(7, user_id="U0001")
    assert env.peek_day() == "1"
    assert env.inspect()["tool_counts"]["peek_day"] == 1
    gym_cls = make_coach_gym(tools=tools)
    gym = gym_cls()
    gym.reset(seed=7, user_id="U0001", days=1)
    public = [name for name in dir(gym) if not name.startswith("_")]
    assert "peek_day" in public
    assert "inspect" not in public
    assert gym.peek_day() == "1"
    names = [row["function"]["name"] for row in tool_schemas(tools)]
    assert names == ["retrieve", "send", "wait_until_evening", "peek_day"]
    assert "peek_day" in system_prompt_for(tools)
    assert gym._system_prompt == system_prompt_for(tools)
