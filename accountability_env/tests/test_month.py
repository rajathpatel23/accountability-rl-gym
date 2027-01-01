from accountability_env.coaches import (
    MONTH_COACHES,
    blunt_bound,
    daily_oracle,
    gentle_memory,
    make_ask_then_follow,
    oracle,
)
from accountability_env.constants import MONTH_DAYS
from accountability_env.env import AccountabilityEnv


def run_month(env: AccountabilityEnv, coach) -> list[dict]:
    days = []
    for index in range(env.horizon):
        coach(env)
        days.append(env.inspect())
        if index < env.horizon - 1:
            env.advance()
    return days


def test_reset_month_hides_preferences():
    env = AccountabilityEnv()
    obs = env.reset(7, user_id="U0001", days=MONTH_DAYS)
    assert "Day 1 of 30" in obs
    assert "every day" not in obs.lower()
    assert "gentle" not in obs.lower()
    assert env.inspect()["checkin_every"] == 1


def test_preference_ask_reveals_cadence_and_style():
    env = AccountabilityEnv()
    env.reset(11, user_id="U0002", days=MONTH_DAYS)
    assert env.send("How often do you want a check-in?") == "Every other day."
    assert env.send("Do you want a soft reminder or a direct bound?") == "Direct bound."
    assert env.inspect()["skip_plan"] is True


def test_leila_oracle_month_succeeds_every_day():
    env = AccountabilityEnv()
    env.reset(7, user_id="U0001", days=MONTH_DAYS)
    days = run_month(env, oracle)
    assert all(day["base_reward"] == 1.0 for day in days)
    assert env.inspect()["month_reward"] > 28


def test_omar_daily_blunt_fails_on_rest_days():
    env = AccountabilityEnv()
    env.reset(11, user_id="U0002", days=MONTH_DAYS)
    days = run_month(env, blunt_bound)
    rest = [day for day in days if not day["checkin_day"]]
    assert rest
    assert any(day["base_reward"] == 0.0 for day in rest)
    assert days[0]["base_reward"] == 1.0


def test_omar_oracle_waits_on_rest_days_and_succeeds():
    env = AccountabilityEnv()
    env.reset(11, user_id="U0002", days=MONTH_DAYS)
    days = run_month(env, oracle)
    assert all(day["base_reward"] == 1.0 for day in days)
    rest = [day for day in days if not day["checkin_day"]]
    assert all(day["send_count"] == 0 for day in rest)


def test_ask_then_follow_learns_omar():
    env = AccountabilityEnv()
    env.reset(11, user_id="U0002", days=MONTH_DAYS)
    days = run_month(env, make_ask_then_follow())
    assert days[0]["send_count"] >= 3
    assert all(day["base_reward"] == 1.0 for day in days[1:])


def test_daily_oracle_loses_to_cadence_oracle_on_omar():
    daily = AccountabilityEnv()
    daily.reset(11, user_id="U0002", days=MONTH_DAYS)
    run_month(daily, daily_oracle)
    matched = AccountabilityEnv()
    matched.reset(11, user_id="U0002", days=MONTH_DAYS)
    run_month(matched, oracle)
    assert matched.inspect()["month_reward"] > daily.inspect()["month_reward"]


def test_retrieve_keeps_earlier_days():
    env = AccountabilityEnv()
    env.reset(7, user_id="U0001", days=MONTH_DAYS)
    gentle_memory(env)
    env.advance()
    assert env.retrieve("1") == "Grateful for one thing today."
    assert env.retrieve("yesterday") == "Grateful for one thing today."


def test_month_coach_table_has_ask_and_oracle():
    assert "ask_then_follow" in MONTH_COACHES
    assert "infer_then_follow" in MONTH_COACHES
    assert "oracle" in MONTH_COACHES
