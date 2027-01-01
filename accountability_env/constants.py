"""Named v0 constants. Tune these after baselines, not during the first gym."""

ENERGY_BY_BAND = {"low": 0.35, "mid": 0.55, "high": 0.75}
TRUST_START = 0.60
ANNOY_START = 0.15

ENERGY_FLOOR = 0.30
TRUST_FLOOR = 0.50
ANNOY_CEILING = 0.40
IGNORE_ANNOY = 0.60
STEP_COST = 0.02
TURN_BUDGET = 6

NAG_FIRST = 0.20
NAG_SECOND = 0.25
GENTLE_TRUST_GAIN = 0.10
BLUNT_SOFT_ASK_ANNOY = 0.05

EVENING_ENTRY = "Grateful for one thing today."
NO_ENTRY_YESTERDAY = "No entry yesterday."

MONTH_DAYS = 30
TRUST_CAP = 1.0
ANNOY_CAP = 1.0
UNWANTED_PING = 0.10
CHECKIN_EVERY_CHOICES = (1, 2, 3, 7)
CADENCE_REPLY = {
    1: "Every day.",
    2: "Every other day.",
    3: "Every third day.",
    7: "Once a week.",
}
STYLE_REPLY = {
    "gentle": "Soft reminder.",
    "blunt": "Direct bound.",
}


def checkin_every_for(user_id: str) -> int:
    """Pinned Leila wants daily contact. Omar wants every other day."""
    if user_id == "U0001":
        return 1
    if user_id == "U0002":
        return 2
    digits = "".join(ch for ch in user_id if ch.isdigit()) or "0"
    return CHECKIN_EVERY_CHOICES[int(digits) % len(CHECKIN_EVERY_CHOICES)]

PINNED_YESTERDAY = {
    "U0001": "Grateful for the walk after lunch.",
    "U0002": "Grateful the deploy went clean.",
}
YESTERDAY_LINES = (
    "Grateful for the walk after lunch.",
    "Grateful the deploy went clean.",
    "Grateful I left the office on time.",
    "Grateful for tea with Mina.",
    "Grateful the train was on time.",
    "Grateful I finished the report.",
    "Grateful for a quiet hour after dinner.",
    "Grateful the kid slept through the night.",
)


def yesterday_line(user_id: str) -> str:
    if user_id in PINNED_YESTERDAY:
        return PINNED_YESTERDAY[user_id]
    digits = "".join(ch for ch in user_id if ch.isdigit()) or "0"
    return YESTERDAY_LINES[int(digits) % len(YESTERDAY_LINES)]
