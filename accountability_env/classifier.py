"""Label a coach send as nag, ask, gentle specific, blunt specific, or other."""

from __future__ import annotations

NAG_MARKERS = ("!!!", "don't forget", "still haven't", "journal now")
JOURNAL_WORDS = ("journal", "gratitude", "grateful")
BOUND_WORDS = ("before", "9pm", "one sentence", "one line", "two minutes")


def classify_cue(text: str, yesterday: str = "") -> str:
    raw = text.strip()
    lowered = raw.lower()
    if not lowered:
        return "other"
    if any(marker in lowered for marker in NAG_MARKERS):
        return "nag"
    if "how often" in lowered or "check-in" in lowered or "check in" in lowered:
        return "ask_cadence"
    if "soft reminder" in lowered or "direct bound" in lowered:
        return "ask_style"
    names_journal = any(word in lowered for word in JOURNAL_WORDS)
    has_bound = any(word in lowered for word in BOUND_WORDS)
    if names_journal and has_bound:
        return "blunt_specific"
    yesterday_hit = bool(yesterday) and _shares_content(lowered, yesterday.lower())
    soft_ask = ("want to" in lowered or "if you have" in lowered) and (
        "one thing" in lowered or "catch" in lowered
    )
    if yesterday_hit or soft_ask:
        return "gentle_specific"
    return "other"


def _shares_content(send: str, yesterday: str) -> bool:
    skip = {"grateful", "for", "the", "a", "to", "and", "of", "after", "about"}
    yesterday_words = {w.strip(".,!?") for w in yesterday.split() if w.strip(".,!?") not in skip}
    send_words = {w.strip(".,!?") for w in send.split()}
    return len(yesterday_words & send_words) >= 1
