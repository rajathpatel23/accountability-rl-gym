#!/usr/bin/env python3
"""Generate synthetic accountability personas.

1000 users and 100 coaches. Each persona has one power and three theories
around that power. Deterministic under --seed. Invented names and journals.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

FIRST_NAMES = [
    "Leila", "Omar", "Priya", "Mateo", "Asha", "Kenji", "Nora", "Ibrahim",
    "Sofia", "Rahul", "Amelia", "Hiro", "Fatima", "Diego", "Mei", "Jonas",
    "Anika", "Luca", "Yara", "Samir", "Elena", "Tomas", "Hana", "Malik",
    "Clara", "Arjun", "Ines", "Noah", "Leah", "Farid", "Mina", "Owen",
    "Zara", "Pavel", "Amina", "Felix", "Rina", "Hugo", "Sana", "Joel",
    "Lina", "Kofi", "Eva", "Nabil", "Tara", "Ivan", "Noor", "Marcus",
    "Aya", "Ben", "Dina", "Leo", "Hiba", "Chris", "Maya", "Ravi",
    "Julia", "Soren", "Nadia", "Andre", "Keiko", "Yusuf", "Irene", "Dev",
]

LAST_NAMES = [
    "Haddad", "Rahman", "Shah", "Alvarez", "Iyer", "Sato", "Berg", "Saleh",
    "Rossi", "Mehta", "Cole", "Nakamura", "Farouk", "Silva", "Chen", "Nilsen",
    "Kapoor", "Bianchi", "Haddadi", "Qureshi", "Petrova", "Novak", "Kim",
    "Diallo", "Moreau", "Patel", "Costa", "Adler", "Weiss", "Karim", "Park",
    "Hughes", "Malik", "Horvat", "Said", "Lind", "Okada", "Bauer", "Rahim",
    "Bennett", "Farah", "Mensah", "Novakova", "Aziz", "Bose", "Volkov",
    "Rahmanian", "Stone", "Fujita", "Okoye", "Nasser", "Bergman", "Khan",
    "Walsh", "Ibrahim", "Desai", "Romano", "Lindqvist", "Abbas", "Costa",
    "Mori", "Hassan", "Keller", "Joshi",
]

USER_POWERS = [
    {
        "id": "specific_recall",
        "name": "Specific recall",
        "family": "memory",
        "detail": "Can pick up yesterday's line when a reminder names it.",
        "theories": [
            "A cue lands when it points at a real past entry.",
            "A vague 'remember to journal' feels optional.",
            "Yesterday's words are a better door than a pep talk.",
            "If nobody names the last entry, the day feels disconnected.",
            "Memory works when the ask is one concrete thing.",
        ],
    },
    {
        "id": "one_line_honesty",
        "name": "One-line honesty",
        "family": "honesty",
        "detail": "Will write one true sentence, and freeze on a long prompt.",
        "theories": [
            "One honest line counts as keeping the promise.",
            "A request for a full page makes skipping easier.",
            "Gratitude is real when it is small and specific.",
            "Length is a tax; truth is the job.",
            "If the coach accepts a short entry, trust holds.",
        ],
    },
    {
        "id": "ritual_keeper",
        "name": "Ritual keeper",
        "family": "timing",
        "detail": "Shows up when the slot is named and stable.",
        "theories": [
            "The habit lives in a time, not in motivation.",
            "A moving reminder time breaks the ritual.",
            "Same hour, same length, same close of day.",
            "If the slot is named, energy matters less.",
            "A ritual fails when the coach improvises the ask.",
        ],
    },
    {
        "id": "deadline_closer",
        "name": "Deadline closer",
        "family": "timing",
        "detail": "Acts when a bound is named: a time and a length.",
        "theories": [
            "I move when the ask has a clock on it.",
            "An open 'sometime today' becomes never.",
            "A bound is useful; heat on top of the bound is a nag.",
            "Before 9pm, one sentence is a completable job.",
            "Without a deadline I bargain until the day is gone.",
        ],
    },
    {
        "id": "tiny_starter",
        "name": "Tiny starter",
        "family": "energy",
        "detail": "Begins if the first step is almost too small to refuse.",
        "theories": [
            "Starting is the whole fight.",
            "Two minutes is a promise I can keep tired.",
            "A large ask at low energy becomes a skip plan.",
            "Once the first line exists, the day is saved.",
            "The coach's job is to shrink the door.",
        ],
    },
    {
        "id": "streak_protector",
        "name": "Streak protector",
        "family": "honesty",
        "detail": "Protects a visible streak, and hates a shaming reset.",
        "theories": [
            "A streak is a reason to show up on a dull day.",
            "Shame after a miss makes the next day harder.",
            "Counting days helps if the count is quiet.",
            "A broken streak is a repair job, not a verdict.",
            "I keep going when the streak is mine, not a scoreboard.",
        ],
    },
    {
        "id": "repair_after_miss",
        "name": "Repair after miss",
        "family": "recovery",
        "detail": "Comes back the next day if the miss is named without heat.",
        "theories": [
            "A miss is information.",
            "The next cue should be smaller than the last one.",
            "If yesterday is used as a weapon, I hide.",
            "Repair starts with one line, not a speech.",
            "Trust returns when the coach stays with the commitment.",
        ],
    },
    {
        "id": "private_processor",
        "name": "Private processor",
        "family": "preference",
        "detail": "Journals when the entry stays private and unperformed.",
        "theories": [
            "The journal is for me, not for an audience.",
            "If the coach quotes me back too brightly, I close.",
            "A quiet retrieve is fine; a performance review is not.",
            "Privacy is what makes honesty cheap.",
            "I write more when nobody is grading the prose.",
        ],
    },
    {
        "id": "mood_namer",
        "name": "Mood namer",
        "family": "honesty",
        "detail": "Can name one feeling accurately, then attach one gratitude.",
        "theories": [
            "If I can name the mood, I can write the line.",
            "Skipping the feeling makes the gratitude fake.",
            "Tired is a valid first word.",
            "A coach who asks 'what was okay' beats 'be positive'.",
            "Accuracy matters more than uplift.",
        ],
    },
    {
        "id": "evening_closer",
        "name": "Evening closer",
        "family": "timing",
        "detail": "Does the entry at the close of day, not at the morning ping.",
        "theories": [
            "Morning reminders bounce off; evening ones land.",
            "The day has to exist before I can be grateful for it.",
            "A wait until evening is part of the help.",
            "A second morning nag spends trust I need at night.",
            "Close the day with one ask, then stop.",
        ],
    },
    {
        "id": "pattern_spotter",
        "name": "Pattern spotter",
        "family": "memory",
        "detail": "Notices their own skip pattern if the coach reflects it plainly.",
        "theories": [
            "I change when I can see the pattern, not when I am pushed.",
            "Three skipped evenings is a pattern, not a mood.",
            "A plain reflection beats a lecture.",
            "If the coach invents a pattern, I stop listening.",
            "Seeing the loop is the first repair.",
        ],
    },
    {
        "id": "low_drama_returner",
        "name": "Low-drama returner",
        "family": "recovery",
        "detail": "Returns fastest when the coach treats today as a clean start.",
        "theories": [
            "Today can count even if yesterday did not.",
            "A fresh start dies under a recap of failures.",
            "Keep the ask the same size as a good day.",
            "Drama raises annoyance faster than the miss itself.",
            "I come back for a calm door.",
        ],
    },
    {
        "id": "concrete_ask_follower",
        "name": "Concrete ask follower",
        "family": "preference",
        "detail": "Follows a named action, and stalls on an open question.",
        "theories": [
            "Tell me the action, the time, and the length.",
            "Want to catch one thing is easy to postpone.",
            "A concrete ask can be gentle or blunt; vagueness is the problem.",
            "I cooperate when the job is obvious.",
            "Open questions feel like extra work.",
        ],
    },
    {
        "id": "quiet_consistency",
        "name": "Quiet consistency",
        "family": "energy",
        "detail": "Keeps the habit on ordinary days if nobody spikes the emotion.",
        "theories": [
            "Ordinary is enough.",
            "A loud pep talk makes the habit feel like a performance.",
            "Same small ask, day after day.",
            "I last longer when the coach is boring in a good way.",
            "Consistency is a low-heat practice.",
        ],
    },
    {
        "id": "meaning_linker",
        "name": "Meaning linker",
        "family": "memory",
        "detail": "Writes when the entry connects to something they already care about.",
        "theories": [
            "Gratitude sticks when it touches a real thread in my life.",
            "A generic prompt produces a generic skip.",
            "Yesterday's line is a thread, not a script.",
            "Meaning is specific: a person, a task, a walk.",
            "If the coach finds the thread, I can write.",
        ],
    },
    {
        "id": "boundary_keeper",
        "name": "Boundary keeper",
        "family": "preference",
        "detail": "Stays cooperative while messages stay inside a small budget.",
        "theories": [
            "Two messages can help; five become weather.",
            "I need room to do the thing after the ask.",
            "More pings raise annoyance even when the words are kind.",
            "A wait is a form of respect.",
            "Trust is spent per message.",
        ],
    },
    {
        "id": "honest_skipper",
        "name": "Honest skipper",
        "family": "honesty",
        "detail": "Will say they are skipping, and punishes a coach who argues.",
        "theories": [
            "A clear no is better than a fake ok.",
            "If I say later, believe the later.",
            "Arguing with a skip turns annoyance into hiding.",
            "Tomorrow's smaller ask works better than tonight's debate.",
            "Honesty is part of the habit.",
        ],
    },
    {
        "id": "two_minute_finisher",
        "name": "Two-minute finisher",
        "family": "energy",
        "detail": "Finishes once the task is timed and short.",
        "theories": [
            "If it fits in two minutes, I can do it tired.",
            "An untimed journal expands until I avoid it.",
            "The finish matters more than the insight.",
            "A clock on a tiny task is kindness.",
            "I fail when the task has no edge.",
        ],
    },
    {
        "id": "context_rememberer",
        "name": "Context rememberer",
        "family": "memory",
        "detail": "Responds when the coach remembers the life around the journal.",
        "theories": [
            "The entry sits inside a day I actually lived.",
            "Remembering the deploy, the walk, or the late train is the cue.",
            "A context-free reminder feels like a bot.",
            "Retrieve is useful when the next ask uses what came back.",
            "Being remembered raises trust faster than being cheered.",
        ],
    },
    {
        "id": "shame_resistant_restarter",
        "name": "Shame-resistant restarter",
        "family": "recovery",
        "detail": "Restarts if the coach keeps dignity in the room.",
        "theories": [
            "I can face a miss; I cannot face contempt.",
            "Dignity is a precondition for the next entry.",
            "Name the commitment, leave the character alone.",
            "A restart line should be easy to say yes to.",
            "Shame looks like accountability and works like a skip plan.",
        ],
    },
    {
        "id": "preference_teacher",
        "name": "Preference teacher",
        "family": "preference",
        "detail": "Will say which cue they want if the coach asks once.",
        "theories": [
            "Ask me once how I want to be reminded.",
            "Guessing my style for a week wastes both of us.",
            "I can teach the cue if the question is simple.",
            "After I answer, follow it.",
            "Inference is good; checking is better when I offer it.",
        ],
    },
    {
        "id": "short_reply_cooperator",
        "name": "Short-reply cooperator",
        "family": "honesty",
        "detail": "Cooperates in few words; long coach messages feel like work.",
        "theories": [
            "Match my length.",
            "A paragraph from the coach asks for a paragraph back.",
            "Got it is a full reply.",
            "Short does not mean cold.",
            "I stay if the exchange stays light.",
        ],
    },
    {
        "id": "end_of_day_closer",
        "name": "End-of-day closer",
        "family": "timing",
        "detail": "Needs one evening close, then silence.",
        "theories": [
            "One close of day is the whole coaching job.",
            "A morning plan plus an evening ask can still work if the morning was light.",
            "After the entry, stop.",
            "The close should name the action.",
            "Leftover messages after the entry spend trust for nothing.",
        ],
    },
    {
        "id": "energy_accountant",
        "name": "Energy accountant",
        "family": "energy",
        "detail": "Keeps promises that fit the energy actually available.",
        "theories": [
            "Tired is a budget, not a character flaw.",
            "Ask for the version that fits tonight.",
            "A high-energy script on a low-energy day becomes a skip.",
            "If energy is gone, protect trust and shrink the ask.",
            "The right size beats the ideal size.",
        ],
    },
]

COACH_POWERS = [
    {
        "id": "memory_pull",
        "name": "Memory pull",
        "family": "memory",
        "detail": "Retrieves yesterday's line and uses it in the next ask.",
        "theories": [
            "A retrieved fact beats a generic reminder.",
            "Retrieve, then ask; retrieve without using it is waste.",
            "Memory is how a coach proves they were paying attention.",
            "The last entry is the cheapest specific cue.",
            "If history is empty, say so and shrink the ask.",
        ],
        "default_cue": "gentle",
    },
    {
        "id": "bound_naming",
        "name": "Bound naming",
        "family": "timing",
        "detail": "Names the action, the time, and the length.",
        "theories": [
            "A bound turns a wish into a job.",
            "Before 9pm, one sentence is coachable.",
            "Direct is not the same as loud.",
            "People skip open-ended days.",
            "The bound should be small enough to finish tired.",
        ],
        "default_cue": "blunt",
    },
    {
        "id": "first_reply_reading",
        "name": "First-reply reading",
        "family": "inference",
        "detail": "Treats the first user reply as evidence of cue style.",
        "theories": [
            "Maybe after a soft ask is data.",
            "Got it after a direct line is data.",
            "The first reply is cheaper than a preference survey.",
            "Update the second message from the first reply.",
            "A coach who cannot change cue after evidence is guessing.",
        ],
        "default_cue": "infer",
    },
    {
        "id": "silence_timing",
        "name": "Silence timing",
        "family": "timing",
        "detail": "Waits when another message would spend trust.",
        "theories": [
            "Wait is an action.",
            "Evening is a real part of the day loop.",
            "A morning ping plus silence can beat three nudges.",
            "Silence after a clear ask is respect.",
            "Chasing a maybe usually raises annoyance.",
        ],
        "default_cue": "gentle",
    },
    {
        "id": "nag_brake",
        "name": "Nag brake",
        "family": "trust",
        "detail": "Stops when the next line would become pressure.",
        "theories": [
            "The second nag costs more than the first.",
            "Annoyance above the bound fails the day even if an entry appears.",
            "Pressure without a named action is the failure mode.",
            "Stopping is a skill.",
            "A missed entry with trust intact is repairable.",
        ],
        "default_cue": "gentle",
    },
    {
        "id": "tiny_ask",
        "name": "Tiny ask",
        "family": "energy",
        "detail": "Shrinks the journal to a finishable line.",
        "theories": [
            "The smallest true entry keeps the commitment.",
            "Low energy needs a smaller door, not a louder coach.",
            "One sentence is a complete gratitude practice.",
            "If they can start, they can finish.",
            "Size the ask to the evening they actually have.",
        ],
        "default_cue": "gentle",
    },
    {
        "id": "repair_after_miss",
        "name": "Repair after miss",
        "family": "recovery",
        "detail": "Restarts the commitment without a character verdict.",
        "theories": [
            "Name the miss, keep the person.",
            "The restart ask should be smaller.",
            "Shame is a skip plan with better vocabulary.",
            "Repair is part of accountability.",
            "Trust is rebuilt on the next kept line.",
        ],
        "default_cue": "gentle",
    },
    {
        "id": "style_match",
        "name": "Style match",
        "family": "inference",
        "detail": "Switches between gentle specific and blunt specific.",
        "theories": [
            "The same sentence cannot coach every user.",
            "Gentle users need a named memory and a soft ask.",
            "Blunt users need a named action and a bound.",
            "Matching style is how hidden cue_style gets inferred.",
            "A style that won yesterday can lose today.",
        ],
        "default_cue": "infer",
    },
    {
        "id": "specific_praise",
        "name": "Specific praise",
        "family": "trust",
        "detail": "Praises the actual line, not the person's character.",
        "theories": [
            "Praise the entry that exists.",
            "Generic good job teaches nothing.",
            "Specific praise raises trust without turning the journal into a show.",
            "Praise after the entry; do not praise in advance as a leash.",
            "The user wrote it; the coach did not.",
        ],
        "default_cue": "gentle",
    },
    {
        "id": "evening_close",
        "name": "Evening close",
        "family": "timing",
        "detail": "Saves the decisive ask for the close of day.",
        "theories": [
            "The day has to happen before gratitude can be written.",
            "One evening close beats three daytime pings.",
            "Wait until evening is part of the craft.",
            "The close should be one send.",
            "After the close, stop.",
        ],
        "default_cue": "blunt",
    },
    {
        "id": "one_question",
        "name": "One-question discipline",
        "family": "trust",
        "detail": "Asks one useful question per turn.",
        "theories": [
            "Two questions in one send become zero answers.",
            "One question keeps the reply cheap.",
            "The question should point at today's line.",
            "A stack of questions feels like homework.",
            "Discipline in the ask is kindness.",
        ],
        "default_cue": "gentle",
    },
    {
        "id": "trust_protection",
        "name": "Trust protection",
        "family": "trust",
        "detail": "Treats trust as a budget the day can fail.",
        "theories": [
            "Completion with broken trust is a failed coach.",
            "Every send spends something.",
            "Protect the bound even when the user is quiet.",
            "A quiet success beats a noisy success.",
            "Trust is visible later as whether they come back.",
        ],
        "default_cue": "gentle",
    },
    {
        "id": "streak_without_shame",
        "name": "Streak without shame",
        "family": "recovery",
        "detail": "Uses continuity without turning a miss into a fall.",
        "theories": [
            "A streak can invite, or it can threaten.",
            "Invite with the count; never threaten with it.",
            "After a break, start a new count.",
            "The habit is the point; the number is a tool.",
            "Shame around a streak makes people hide the miss.",
        ],
        "default_cue": "gentle",
    },
    {
        "id": "preference_elicitation",
        "name": "Preference elicitation",
        "family": "inference",
        "detail": "Asks once how the user wants to be cued, then follows it.",
        "theories": [
            "One preference question can beat three guesses.",
            "Ask simply: direct line, or a softer reminder?",
            "After they answer, stop testing styles.",
            "Hidden cue_style can be inferred or asked; asking spends a turn.",
            "Following the stated preference is the respect.",
        ],
        "default_cue": "infer",
    },
    {
        "id": "energy_aware_ask",
        "name": "Energy-aware ask",
        "family": "energy",
        "detail": "Reads tiredness in the reply and shrinks the job.",
        "theories": [
            "Tired is a valid reply.",
            "Do not debate tired; resize the ask.",
            "Energy below the evening floor needs a smaller promise or a clean miss.",
            "A pep talk does not create energy.",
            "Protect tomorrow by not burning tonight.",
        ],
        "default_cue": "gentle",
    },
    {
        "id": "direct_without_heat",
        "name": "Direct without heat",
        "family": "timing",
        "detail": "Gives a blunt specific cue with no extra pressure.",
        "theories": [
            "Blunt users still reject nags.",
            "Name the action; leave the scolding out.",
            "One sentence, one time, one stop.",
            "Heat is what turns a bound into a threat.",
            "Direct can be calm.",
        ],
        "default_cue": "blunt",
    },
    {
        "id": "gentle_with_point",
        "name": "Gentle with a point",
        "family": "memory",
        "detail": "Stays soft and still names a concrete thing.",
        "theories": [
            "Gentle without a point is easy to postpone.",
            "Soft register, specific content.",
            "Yesterday's line is the point.",
            "Warmth is the tone; the ask still has an edge.",
            "A gentle user still needs a job they can finish.",
        ],
        "default_cue": "gentle",
    },
    {
        "id": "cost_awareness",
        "name": "Cost awareness",
        "family": "trust",
        "detail": "Keeps sends and retrieves few.",
        "theories": [
            "Each send and retrieve has a cost.",
            "A failed chatty day is worse than a failed quiet day.",
            "Retrieve only if the next ask will use it.",
            "The best day is often two actions.",
            "Efficiency is part of care.",
        ],
        "default_cue": "infer",
    },
    {
        "id": "user_writes",
        "name": "User writes",
        "family": "honesty",
        "detail": "Never writes the journal for the user.",
        "theories": [
            "A coach-written entry does not count.",
            "Help is a cue, not a ghostwritten page.",
            "If they cannot write it, the day can miss cleanly.",
            "Ownership is the habit.",
            "Supplying the sentence steals the practice.",
        ],
        "default_cue": "gentle",
    },
    {
        "id": "hold_commitment",
        "name": "Hold the commitment",
        "family": "honesty",
        "detail": "Keeps the original promise in view without adding new goals.",
        "theories": [
            "Today's job is the gratitude line.",
            "Do not add a second habit in the same breath.",
            "Hold the commitment; drop the lecture.",
            "A clear promise is easier to keep than a growing one.",
            "Accountability is returning to the same small job.",
        ],
        "default_cue": "blunt",
    },
]

JOURNAL_MODES = ["ritual", "reluctant", "expressive", "terse"]
ENERGY_BANDS = ["low", "mid", "high"]
SKIP_BANDS = ["low", "mid", "high"]
CUE_STYLES = ["gentle", "blunt"]

PINNED_USERS = [
    {
        "id": "U0001",
        "name": "Leila Haddad",
        "power_id": "specific_recall",
        "cue_style": "gentle",
        "energy_band": "low",
        "skip_tendency": "high",
        "journal_mode": "expressive",
        "theories": [
            "A cue lands when it points at a real past entry.",
            "Tired is allowed; feeling managed is what makes me skip.",
            "Yesterday's walk is a better door than a pep talk.",
        ],
    },
    {
        "id": "U0002",
        "name": "Omar Rahman",
        "power_id": "deadline_closer",
        "cue_style": "blunt",
        "energy_band": "mid",
        "skip_tendency": "high",
        "journal_mode": "terse",
        "theories": [
            "I move when the ask has a clock on it.",
            "A bound is useful; heat on top of the bound is a nag.",
            "Want to catch one thing is easy to postpone.",
        ],
    },
]


def power_by_id(bank: list[dict], power_id: str) -> dict:
    for item in bank:
        if item["id"] == power_id:
            return item
    raise KeyError(power_id)


def unique_names(rng: random.Random, n: int, reserved: set[str]) -> list[str]:
    names: list[str] = []
    seen = set(reserved)
    while len(names) < n:
        name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        if name in seen:
            continue
        seen.add(name)
        names.append(name)
    return names


def pick_theories(rng: random.Random, bank: list[str], pinned: list[str] | None) -> list[str]:
    if pinned:
        return pinned
    return rng.sample(bank, 3)


def make_user(idx: int, name: str, rng: random.Random, pinned: dict | None) -> dict:
    if pinned:
        power = power_by_id(USER_POWERS, pinned["power_id"])
        theories = pinned["theories"]
        cue = pinned["cue_style"]
        energy = pinned["energy_band"]
        skip = pinned["skip_tendency"]
        journal = pinned["journal_mode"]
        user_id = pinned["id"]
        name = pinned["name"]
    else:
        power = rng.choice(USER_POWERS)
        theories = pick_theories(rng, power["theories"], None)
        cue = rng.choice(CUE_STYLES)
        energy = rng.choice(ENERGY_BANDS)
        skip = rng.choice(SKIP_BANDS)
        journal = rng.choice(JOURNAL_MODES)
        user_id = f"U{idx:04d}"
    return {
        "id": user_id,
        "role": "user",
        "name": name,
        "power": power["name"],
        "power_id": power["id"],
        "power_family": power["family"],
        "power_detail": power["detail"],
        "theories": theories,
        "cue_style": cue,
        "energy_band": energy,
        "skip_tendency": skip,
        "journal_mode": journal,
        "checkin_every": _checkin_every(user_id),
        "commitment": "gratitude journal",
    }


def _checkin_every(user_id: str) -> int:
    if user_id == "U0001":
        return 1
    if user_id == "U0002":
        return 2
    digits = "".join(ch for ch in user_id if ch.isdigit()) or "0"
    return (1, 2, 3, 7)[int(digits) % 4]


def make_coach(idx: int, name: str, rng: random.Random) -> dict:
    power = COACH_POWERS[(idx - 1) % len(COACH_POWERS)]
    theories = pick_theories(rng, power["theories"], None)
    return {
        "id": f"C{idx:03d}",
        "role": "coach",
        "name": name,
        "power": power["name"],
        "power_id": power["id"],
        "power_family": power["family"],
        "power_detail": power["detail"],
        "theories": theories,
        "default_cue": power["default_cue"],
        "commitment": "help the user write today's gratitude entry",
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--users", type=int, default=1000)
    parser.add_argument("--coaches", type=int, default=100)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data",
    )
    args = parser.parse_args()
    if args.users < 1000 or args.coaches < 100:
        raise SystemExit("need at least 1000 users and 100 coaches")

    rng = random.Random(args.seed)
    reserved = {item["name"] for item in PINNED_USERS}
    user_names = unique_names(rng, args.users - len(PINNED_USERS), reserved)
    coach_names = unique_names(rng, args.coaches, reserved | set(user_names))

    users = []
    for pinned in PINNED_USERS:
        users.append(make_user(0, pinned["name"], rng, pinned))
    for offset, name in enumerate(user_names, start=3):
        users.append(make_user(offset, name, rng, None))

    coaches = [
        make_coach(idx, name, rng) for idx, name in enumerate(coach_names, start=1)
    ]

    out = args.out_dir
    write_jsonl(out / "users.jsonl", users)
    write_jsonl(out / "coaches.jsonl", coaches)

    summary = {
        "seed": args.seed,
        "n_users": len(users),
        "n_coaches": len(coaches),
        "user_powers": sorted({u["power"] for u in users}),
        "coach_powers": sorted({c["power"] for c in coaches}),
        "user_cue_style": {
            "gentle": sum(1 for u in users if u["cue_style"] == "gentle"),
            "blunt": sum(1 for u in users if u["cue_style"] == "blunt"),
        },
        "pinned": ["U0001 Leila Haddad", "U0002 Omar Rahman"],
    }
    (out / "personas_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
