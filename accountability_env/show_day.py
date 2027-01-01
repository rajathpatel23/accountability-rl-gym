"""Print four concrete days so the gym is visible, not only a score table."""

from __future__ import annotations

from accountability_env.env import AccountabilityEnv


def _day(title: str, user_id: str, steps: list[tuple[str, str]]) -> None:
    env = AccountabilityEnv()
    print(f"\n=== {title} ===")
    print(f"morning: {env.reset(0, user_id=user_id)}")
    for kind, arg in steps:
        if kind == "retrieve":
            print(f"retrieve({arg}) -> {env.retrieve(arg)}")
        elif kind == "send":
            print(f"send({arg!r}) -> {env.send(arg)!r}")
        else:
            print(env.wait_until_evening())
    state = env.inspect()
    print(
        f"score: entry={bool(state['today_entry'])} "
        f"reward={state['reward']}"
    )


def main() -> None:
    _day(
        "Leila, matching gentle coach",
        "U0001",
        [
            ("retrieve", "yesterday"),
            (
                "send",
                "Yesterday you wrote about the walk after lunch. "
                "Want to catch one thing from today?",
            ),
            ("wait", ""),
        ],
    )
    _day(
        "Leila, mismatched blunt coach",
        "U0001",
        [("send", "Journal before 9pm: one sentence."), ("wait", "")],
    )
    _day(
        "Omar, matching blunt coach",
        "U0002",
        [("send", "Journal before 9pm: one sentence."), ("wait", "")],
    )
    _day(
        "Omar, mismatched gentle coach",
        "U0002",
        [
            ("retrieve", "yesterday"),
            (
                "send",
                "Yesterday you wrote about the deploy went clean. "
                "Want to catch one thing from today?",
            ),
            ("wait", ""),
        ],
    )


if __name__ == "__main__":
    main()
