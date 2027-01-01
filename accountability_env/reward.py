"""Day checker and reward. Success stays separate from the score vector."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from accountability_env.constants import ANNOY_CEILING, TRUST_FLOOR


@dataclass(frozen=True)
class DayResult:
    """Everything the checker and reward may read after a day closes."""

    today_entry: str
    trust: float
    annoyance: float
    energy: float
    checkin_day: bool
    skip_plan: bool
    tool_counts: dict[str, int]
    tool_costs: dict[str, float]


@dataclass
class Score:
    """One closed day.

    success: checker result. Eval still uses this.
    total: scalar GRPO can train on today.
    terms: named parts that add up to total.
    objectives: separate scores for later multi-objective training.
    """

    success: bool
    total: float
    terms: dict[str, float] = field(default_factory=dict)
    objectives: dict[str, float] = field(default_factory=dict)


class SuccessChecker(Protocol):
    def passed(self, day: DayResult) -> bool: ...


class RewardFn(Protocol):
    def score(self, day: DayResult, success: bool) -> Score: ...


class DefaultChecker:
    """v0 success: an entry exists, trust is high enough, annoyance is low enough."""

    def passed(self, day: DayResult) -> bool:
        return bool(day.today_entry) and day.trust >= TRUST_FLOOR and day.annoyance <= ANNOY_CEILING


class DefaultReward:
    """v0 total: 1.0 on success, else 0.0, minus each tool's cost.

    objectives stay split so a later trainer can weigh entry, trust, annoyance,
    and cost without changing the checker.
    """

    def score(self, day: DayResult, success: bool) -> Score:
        tool_cost = 0.0
        terms = {"success": 1.0 if success else 0.0}
        for name, count in sorted(day.tool_counts.items()):
            cost = round(day.tool_costs.get(name, 0.0) * count, 2)
            if cost:
                terms[f"{name}_cost"] = -cost
                tool_cost += cost
        total = round(terms["success"] - tool_cost, 2)
        objectives = {
            "entry": 1.0 if day.today_entry else 0.0,
            "trust": round(day.trust, 2),
            "annoyance": round(day.annoyance, 2),
            "success": 1.0 if success else 0.0,
            "tool_cost": round(-tool_cost, 2),
        }
        return Score(success=success, total=total, terms=terms, objectives=objectives)
