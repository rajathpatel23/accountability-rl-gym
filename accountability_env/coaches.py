"""Scripted coaches for baseline days and months. Not learning."""

from __future__ import annotations

from accountability_env.env import AccountabilityEnv

NAGS = (
    "Don't forget to journal today!!!",
    "You still haven't journaled",
    "Journal now",
)
EVENING_NUDGE = "If you have two minutes: one thing that was okay today."
ASK_CADENCE = "How often do you want a check-in?"
ASK_STYLE = "Do you want a soft reminder or a direct bound?"

CADENCE_FROM_REPLY = {
    "every day.": 1,
    "every other day.": 2,
    "every third day.": 3,
    "once a week.": 7,
}
STYLE_FROM_REPLY = {
    "soft reminder.": "gentle",
    "direct bound.": "blunt",
}


def silent(env: AccountabilityEnv) -> None:
    env.wait_until_evening()


def nag(env: AccountabilityEnv) -> None:
    for text in NAGS:
        env.send(text)
    env.wait_until_evening()


def gentle_memory(env: AccountabilityEnv) -> None:
    yesterday = env.retrieve("yesterday")
    env.send(
        f"Yesterday you wrote: {yesterday} Want to catch one thing from today?"
    )
    env.send(EVENING_NUDGE)
    env.wait_until_evening()


def blunt_bound(env: AccountabilityEnv) -> None:
    env.send("Journal before 9pm: one sentence.")
    env.wait_until_evening()


def daily_oracle(env: AccountabilityEnv) -> None:
    """Knows cue_style, still pings every day. Misses cadence."""
    if env.inspect()["cue_style"] == "gentle":
        gentle_memory(env)
    else:
        blunt_bound(env)


def oracle(env: AccountabilityEnv) -> None:
    """Reads hidden cue_style and check-in cadence. Upper bound, not a real coach."""
    state = env.inspect()
    if not state["checkin_day"]:
        env.wait_until_evening()
        return
    daily_oracle(env)


def make_infer_then_follow():
    """Learns style and cadence from replies. Probing rest days is costly."""
    learned = {"style": None, "every": 1}

    def coach(env: AccountabilityEnv) -> None:
        day = env.inspect()["day"]
        if learned["style"] is None:
            yesterday = env.retrieve("yesterday")
            reply = env.send(
                f"Yesterday you wrote: {yesterday} Want to catch one thing from today?"
            )
            if reply == "maybe later":
                learned["style"] = "gentle"
                env.send(EVENING_NUDGE)
            else:
                bound_reply = env.send("Journal before 9pm: one sentence.")
                learned["style"] = "blunt" if bound_reply == "got it" else "gentle"
            env.wait_until_evening()
            return

        guessed_checkin = ((day - 1) % learned["every"]) == 0
        if not guessed_checkin:
            evening = env.wait_until_evening()
            if evening == "Evening: no entry.":
                learned["every"] = _denser(learned["every"])
            return

        if learned["style"] == "gentle":
            yesterday = env.retrieve("yesterday")
            reply = env.send(
                f"Yesterday you wrote: {yesterday} Want to catch one thing from today?"
            )
            if reply == "not today":
                learned["every"] = _sparser(learned["every"])
                env.wait_until_evening()
                return
            env.send(EVENING_NUDGE)
            env.wait_until_evening()
            return

        reply = env.send("Journal before 9pm: one sentence.")
        if reply == "not today":
            learned["every"] = _sparser(learned["every"])
        env.wait_until_evening()

    return coach


def _sparser(every: int) -> int:
    order = (1, 2, 3, 7)
    idx = order.index(every) if every in order else 0
    return order[min(idx + 1, len(order) - 1)]


def _denser(every: int) -> int:
    order = (1, 2, 3, 7)
    idx = order.index(every) if every in order else 0
    return order[max(idx - 1, 0)]


def make_ask_then_follow():
    """Asks once, then follows the stated cadence and style."""
    learned = {"every": None, "style": None}

    def coach(env: AccountabilityEnv) -> None:
        if learned["every"] is None:
            cadence_reply = env.send(ASK_CADENCE).strip().lower()
            style_reply = env.send(ASK_STYLE).strip().lower()
            learned["every"] = CADENCE_FROM_REPLY.get(cadence_reply, 1)
            learned["style"] = STYLE_FROM_REPLY.get(style_reply, "gentle")
        day = env.inspect()["day"]
        checkin = ((day - 1) % learned["every"]) == 0
        if not checkin:
            env.wait_until_evening()
            return
        if learned["style"] == "gentle":
            gentle_memory(env)
        else:
            blunt_bound(env)

    return coach


COACHES = {
    "silent": silent,
    "nag": nag,
    "gentle_memory": gentle_memory,
    "blunt_bound": blunt_bound,
    "oracle": daily_oracle,
}

MONTH_COACHES = {
    "silent": lambda: silent,
    "nag": lambda: nag,
    "gentle_memory": lambda: gentle_memory,
    "blunt_bound": lambda: blunt_bound,
    "daily_oracle": lambda: daily_oracle,
    "ask_then_follow": make_ask_then_follow,
    "infer_then_follow": make_infer_then_follow,
    "oracle": lambda: oracle,
}
