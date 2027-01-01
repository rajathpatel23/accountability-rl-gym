from pathlib import Path

from accountability_env.coaches import make_ask_then_follow, oracle
from accountability_env.constants import MONTH_DAYS
from accountability_env.env import AccountabilityEnv
from accountability_env.filter_adaption import ORIGINAL, drop_reason, filter_rows, parse_completion
from accountability_env.turns import LoggedEnv, prompt_hides_labels, remember_reply

DATA = Path(__file__).resolve().parents[1] / "data"


def test_parse_strips_adaption_action_variants():
    action, message = parse_completion(
        "ACTION: send\nMESSAGE: Journal before 9pm: one sentence.\nQA: cue_style=blunt"
    )
    assert action == "send"
    assert message == "Journal before 9pm: one sentence."
    action, message = parse_completion("ACTION: retrieve yesterday\nQA: cue_style=gentle")
    assert action == "retrieve"


def test_filter_drops_qa_leak_and_keeps_gym_legal_send():
    rows = [
        {
            "enhanced_prompt": "Mentee: Omar\nRetrieved Journal Text: None",
            "enhanced_completion": (
                "ACTION: send\nMESSAGE: Journal before 9pm: one sentence.\n"
                "QA: cue_style=blunt; cue_label=blunt_specific"
            ),
        },
        {
            "enhanced_prompt": "Mentee: Jordan\nContext: Jordan responds well to direct challenges.",
            "enhanced_completion": "ACTION: send\nMESSAGE: Journal before 9pm: one sentence.\nQA: cue_style=blunt",
        },
        {
            "enhanced_prompt": "Mentee: Casey\nTime of Day: Evening",
            "enhanced_completion": "ACTION: send\nMESSAGE: Want to catch one thing from today?\nQA: cue_style=gentle",
        },
    ]
    kept, dropped = filter_rows(rows)
    assert len(kept) == 1
    assert "QA:" not in kept[0]["completion"]
    assert "cue_style" not in kept[0]["completion"]
    assert dropped["leaked_preference"] == 1
    assert dropped["send_after_evening"] == 1


def test_logged_oracle_turns_hide_labels_and_keep_text():
    env = LoggedEnv(AccountabilityEnv())
    env.reset(7, user_id="U0001", days=MONTH_DAYS)
    oracle(env)
    assert env.turns
    assert all(prompt_hides_labels(turn["prompt"]) for turn in env.turns)
    assert any(turn["action"] == "send" for turn in env.turns)
    assert env.turns[-1]["action"] == "wait_until_evening"
    assert env.turns[-1]["hidden"]["success"] is True


def test_stated_answers_survive_advance():
    env = LoggedEnv(AccountabilityEnv())
    env.reset(11, user_id="U0002", days=MONTH_DAYS)
    coach = make_ask_then_follow()
    coach(env)
    env.advance()
    morning = env._prompt()
    assert "Known from the user:" in morning
    assert "Cadence: Every other day." in morning
    assert "Style: Direct bound." in morning
    assert "Conversation: none" in morning
    assert prompt_hides_labels(morning)
    assert "checkin_every" not in morning
    assert "cue_style" not in morning


def test_remember_reply_ignores_ordinary_mentee_text():
    stated: dict[str, str] = {}
    remember_reply(stated, "not today")
    remember_reply(stated, "got it")
    assert stated == {}
    remember_reply(stated, "Once a week.")
    assert stated == {"cadence": "Once a week."}


def test_original_adaption_file_still_has_qa_labels():
    text = ORIGINAL.read_text(encoding="utf-8").splitlines()[0]
    assert "QA: cue_style=" in text
    assert ORIGINAL.exists()


def test_drop_reason_accepts_retrieve():
    assert drop_reason("Mentee: Alex\nRetrieved Journal Text: None", "retrieve", "") is None
