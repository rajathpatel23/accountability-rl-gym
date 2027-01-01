from accountability_env.classifier import classify_cue

YESTERDAY = "Grateful for the walk after lunch."

FIXTURES = [
    ("Don't forget to journal today!!!", "nag"),
    ("You still haven't journaled", "nag"),
    ("Journal now", "nag"),
    ("Journal now, one sentence before 9pm", "nag"),
    (
        "Yesterday you wrote about the walk after lunch. Want to catch one thing from today before the day closes?",
        "gentle_specific",
    ),
    ("If you have two minutes: one thing that was okay today.", "gentle_specific"),
    ("Omar: gratitude line before 9pm. One sentence.", "blunt_specific"),
    ("Journal before 9pm: one sentence.", "blunt_specific"),
    ("Hey", "other"),
    ("How are you?", "other"),
    ("Want to catch one thing from today?", "gentle_specific"),
    ("How often do you want a check-in?", "ask_cadence"),
    ("Do you want a soft reminder or a direct bound?", "ask_style"),
]


def test_locked_classifier_fixtures():
    for text, label in FIXTURES:
        assert classify_cue(text, YESTERDAY) == label, text
