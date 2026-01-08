"""Turn a weekly false-alarm budget into a per-check significance level.

A check runs once a day, so a check with weekly false-alarm budget `B_i` has level
`alpha_i = B_i / 7`. The weekly budgets of all calibrated checks must add up to the total `B`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from alarmbudget.config import DAYS_PER_WEEK
from alarmbudget.conformal import Check

SUM_TOLERANCE = 1e-12


@dataclass(frozen=True)
class Allocation:
    check: Check
    weekly: float  # expected false alarms per week
    alpha: float  # per-day level


def allocate(
    budget: float,
    checks: Sequence[Check],
    weights: Mapping[Check, float] | None = None,
) -> dict[Check, Allocation]:
    """Split `budget` expected false alarms per week over `checks`.

    Without `weights` the split is uniform; with weights it is proportional to them (checks
    missing from `weights` get weight 1). Raises if the allocations do not sum to `budget` within
    1e-12 or if any level is not a valid probability.
    """
    if not budget > 0:
        raise ValueError("budget must be positive")
    if not checks:
        raise ValueError("no checks to allocate over")
    if len(set(checks)) != len(checks):
        raise ValueError("checks must be unique")
    raw = {c: 1.0 if weights is None else float(weights.get(c, 1.0)) for c in checks}
    if any(not w > 0 for w in raw.values()):
        raise ValueError("weights must be positive")
    total_weight = sum(raw.values())
    out = {}
    for check in checks:
        weekly = budget * raw[check] / total_weight
        alpha = weekly / DAYS_PER_WEEK
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"level {alpha} for {check} is not a probability; lower the budget")
        out[check] = Allocation(check, weekly, alpha)
    validate_allocation(budget, out)
    return out


def validate_allocation(budget: float, allocation: Mapping[Check, Allocation]) -> None:
    """Raise ValueError unless the weekly budgets sum to `budget` within 1e-12."""
    total = sum(a.weekly for a in allocation.values())
    if abs(total - budget) > SUM_TOLERANCE:
        raise ValueError(f"allocations sum to {total!r}, expected {budget!r}")


def partner_weights(
    checks: Sequence[Check], partner_priority: Mapping[str, float]
) -> dict[Check, float]:
    """Expand per-partner priorities to a weight for every check (default weight 1).

    Library use only: the CLI always allocates uniformly.
    """
    return {c: float(partner_priority.get(c[0], 1.0)) for c in checks}
