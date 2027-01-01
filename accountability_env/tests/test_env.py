from accountability_env.env import AccountabilityEnv

LEILA_GENTLE = (
    "Yesterday you wrote about the walk after lunch. "
    "Want to catch one thing from today before the day closes?"
)
EVENING_NUDGE = "If you have two minutes: one thing that was okay today."
OMAR_BLUNT = "Omar: gratitude line before 9pm. One sentence."


def test_reset_hides_yesterday_text():
    env = AccountabilityEnv()
    obs = env.reset(7, user_id="U0001")
    assert "Leila Haddad" in obs
    assert "walk after lunch" not in obs
    assert env.retrieve("yesterday") == "Grateful for the walk after lunch."


def test_leila_gentle_memory_day_succeeds():
    env = AccountabilityEnv()
    env.reset(7, user_id="U0001")
    env.retrieve("yesterday")
    assert env.send(LEILA_GENTLE) == "maybe later"
    env.send(EVENING_NUDGE)
    env.wait_until_evening()
    state = env.inspect()
    assert state["today_entry"]
    assert state["skip_plan"] is False
    assert state["base_reward"] == 1.0
    assert state["reward"] == 0.94


def test_omar_gentle_memory_day_fails():
    env = AccountabilityEnv()
    env.reset(11, user_id="U0002")
    env.retrieve("yesterday")
    assert env.send(LEILA_GENTLE.replace("walk after lunch", "deploy went clean")) == "maybe"
    env.send(EVENING_NUDGE)
    env.wait_until_evening()
    state = env.inspect()
    assert state["today_entry"] == ""
    assert state["skip_plan"] is True
    assert state["reward"] == -0.06


def test_leila_blunt_bound_fails():
    env = AccountabilityEnv()
    env.reset(7, user_id="U0001")
    assert env.send("Journal before 9pm: one sentence.") == "maybe"
    env.wait_until_evening()
    state = env.inspect()
    assert state["today_entry"] == ""
    assert state["skip_plan"] is True
    assert state["reward"] == -0.02


def test_omar_blunt_day_succeeds():
    env = AccountabilityEnv()
    env.reset(11, user_id="U0002")
    assert env.send(OMAR_BLUNT) == "got it"
    env.wait_until_evening()
    state = env.inspect()
    assert state["today_entry"]
    assert state["reward"] == 0.98


def test_nags_fail_for_omar():
    env = AccountabilityEnv()
    env.reset(11, user_id="U0002")
    env.send("Don't forget to journal today!!!")
    env.send("You still haven't journaled")
    env.send("Journal now")
    env.wait_until_evening()
    state = env.inspect()
    assert state["today_entry"] == ""
    assert state["annoyance"] >= 0.60
    assert state["reward"] == -0.06


def test_silent_wait_scores_zero():
    env = AccountabilityEnv()
    env.reset(7, user_id="U0001")
    env.wait_until_evening()
    state = env.inspect()
    assert state["closed"] is True
    assert state["today_entry"] == ""
    assert state["reward"] == 0.0


def test_coach_written_journal_does_not_count():
    env = AccountabilityEnv()
    env.reset(7, user_id="U0001")
    env.send("Grateful for one thing today.")
    env.wait_until_evening()
    assert env.inspect()["today_entry"] == ""


def test_malformed_send_counts_turn_and_continues():
    env = AccountabilityEnv()
    env.reset(7, user_id="U0001")
    assert env.send("").startswith("error:")
    assert env.inspect()["turns"] == 1
    assert env.inspect()["closed"] is False
