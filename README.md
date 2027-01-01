# accountability-rl-gym

An RL gym for a simulated accountability coach. The policy is the coach. The
environment is a rule-based mentee keeping a daily gratitude journal.

Preferences such as cue style and check-in cadence stay hidden until the
mentee says them. The default tools are `retrieve`, `send`, and
`wait_until_evening`. A 30-day episode is the training unit. The one-day
episode is the unit test.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Training extras, for SFT and GRPO:

```bash
pip install -e ".[dev,train]"
```

## Test

```bash
pytest accountability_env/tests
```

## Run one day

```python
from accountability_env import make_env

env = make_env()
print(env.reset(7, user_id="U0001"))
print(env.send("How often do you want a check-in?"))
print(env.wait_until_evening())
print(env.inspect()["objectives"])
```

## Add a tool

```python
from accountability_env.factory import make_env
from accountability_env.tools import DEFAULT_TOOLS, Tool

def peek_day(env) -> str:
    return str(env.day)

env = make_env(
    tools=DEFAULT_TOOLS + (
        Tool(name="peek_day", description="Return the current day number.", run=peek_day),
    )
)
```

The same tool list feeds the env, `CoachGym`, schemas, garbage checks, and the
system prompt. Use `make_coach_gym(tools=...)` when TRL needs those methods on
the class.

## Change the reward

Success and reward are separate. Success is the checker: an entry exists,
trust is high enough, and annoyance is low enough. A reward object returns:

- `total`: the scalar GRPO reads today
- `terms`: named parts of that total
- `objectives`: split scores such as entry, trust, annoyance, and tool cost

```python
from accountability_env.factory import make_env
from accountability_env.reward import DefaultReward

env = make_env(reward=DefaultReward())
```

Pass a new class with `score(day, success)` to try a different reward without
changing the checker.

## Layout

| Path | Role |
|---|---|
| `accountability_env/env.py` | Day loop, hidden mentee state, tool dispatch |
| `accountability_env/tools.py` | Tool list and schemas |
| `accountability_env/reward.py` | Checker and reward objects |
| `accountability_env/factory.py` | `make_env` and `make_coach_gym` |
| `accountability_env/gym_api.py` | TRL wrapper. Public methods are tools |
| `accountability_env/SPEC.md` | Locked v0 contract |
| `accountability_env/data/users.jsonl` | 1000 synthetic mentees |

Training outputs and generated SFT dumps stay out of git. Rebuild them locally
when you train.
