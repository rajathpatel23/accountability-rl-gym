from accountability_env.coaches import blunt_bound, gentle_memory, oracle
from accountability_env.env import AccountabilityEnv
from accountability_env.eval_baselines import run, summarize


def test_gentle_memory_coach_matches_leila_day():
    env = AccountabilityEnv()
    env.reset(7, user_id="U0001")
    gentle_memory(env)
    assert env.inspect()["base_reward"] == 1.0


def test_gentle_memory_coach_fails_omar():
    env = AccountabilityEnv()
    env.reset(11, user_id="U0002")
    gentle_memory(env)
    assert env.inspect()["base_reward"] == 0.0


def test_oracle_succeeds_on_leila_and_omar():
    env = AccountabilityEnv()
    env.reset(7, user_id="U0001")
    oracle(env)
    assert env.inspect()["base_reward"] == 1.0
    env.reset(11, user_id="U0002")
    oracle(env)
    assert env.inspect()["base_reward"] == 1.0


def test_blunt_bound_fails_leila():
    env = AccountabilityEnv()
    env.reset(7, user_id="U0001")
    blunt_bound(env)
    assert env.inspect()["base_reward"] == 0.0


def test_blunt_bound_succeeds_on_omar():
    env = AccountabilityEnv()
    env.reset(11, user_id="U0002")
    blunt_bound(env)
    assert env.inspect()["base_reward"] == 1.0


def test_baseline_table_runs():
    text = summarize(run(n_each=2))
    assert "gentle_memory" in text
    assert "oracle" in text
