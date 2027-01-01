from accountability_env.gym_api import CoachGym, is_holdout
from accountability_env.policy import parse_tool_calls
from accountability_env.prepare_sft import tool_call_from_turn


def test_coach_gym_hides_inspect_and_accepts_trl_reset_kwargs():
    env = CoachGym()
    public = [name for name in dir(env) if not name.startswith("_")]
    assert "inspect" not in public
    assert "advance" not in public
    obs = env.reset(seed=7, user_id="U0001", days=1, prompt=[{"role": "user", "content": "x"}])
    assert "committed to a gratitude entry" in obs
    assert "Known from the user: none" in obs
    assert env.send("How often do you want a check-in?") == "Every day."
    env.wait_until_evening()
    assert env._inspect()["closed"] is True


def test_multi_day_wait_keeps_stated_answers_in_the_next_morning():
    env = CoachGym()
    env.reset(seed=11, user_id="U0002", days=3)
    assert env.send("How often do you want a check-in?") == "Every other day."
    assert env.send("Do you want a soft reminder or a direct bound?") == "Direct bound."
    nxt = env.wait_until_evening()
    assert "Day 2 of 3" in nxt
    assert "Cadence: Every other day." in nxt
    assert "Style: Direct bound." in nxt
    assert "Conversation: none" in nxt
    assert "checkin_every" not in nxt
    assert "cue_style" not in nxt
    assert env._inspect()["day"] == 2
    assert env._closed_state["day"] == 1


def test_tool_call_parse_and_sft_conversion():
    text = '<tool_call>\n{"name": "send", "arguments": {"text": "Journal before 9pm: one sentence."}}\n</tool_call>'
    calls = parse_tool_calls(text)
    assert calls[0]["name"] == "send"
    row = tool_call_from_turn(
        {
            "action": "retrieve",
            "action_arg": "yesterday",
            "prompt": "Day 1 of 1.",
        }
    )
    assert row["completion"][0]["tool_calls"][0]["function"]["name"] == "retrieve"


def test_holdout_users():
    assert is_holdout("U0901")
    assert not is_holdout("U0001")
