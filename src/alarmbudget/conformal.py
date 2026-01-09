"""Two-sided split-conformal thresholds on absolute standardised residuals."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

Check = tuple[str, str]  # (partner, metric)

CALIBRATED = "calibrated"
UNCALIBRATABLE = "uncalibratable"


@dataclass(frozen=True)
class Threshold:
    """A check's threshold. `value` is None when the check is uncalibratable."""

    status: str
    alpha: float
    n: int
    k: int
    value: float | None = None

    @property
    def calibrated(self) -> bool:
        return self.status == CALIBRATED


def conformal_rank(n: int, alpha: float) -> int:
    """Rank `k = ceil((n + 1) * (1 - alpha))` of the order statistic that bounds the miss rate.

    The `1e-9` is a floating-point guard only, so that products like 20 * 0.95 do not round up to
    the next integer. It is not a statistical tolerance: for levels whose product lies within 1e-9
    above an integer it would give the lower rank, and no level used here comes that close.
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1")
    return math.ceil((n + 1) * (1.0 - alpha) - 1e-9)


def conformal_threshold(scores: np.ndarray | pd.Series, alpha: float) -> Threshold:
    """k-th smallest score, or an uncalibratable threshold when k exceeds the sample size.

    With exchangeable scores a new score exceeds the returned value with probability at most
    `alpha`. When `k > n` no finite order statistic gives that guarantee and the check is
    reported as uncalibratable instead of being clipped to the sample maximum.
    """
    arr = np.sort(np.asarray(scores, dtype=float))
    arr = arr[~np.isnan(arr)]
    n = int(arr.size)
    k = conformal_rank(n, alpha)
    if k > n or k < 1:
        return Threshold(UNCALIBRATABLE, alpha, n, k)
    return Threshold(CALIBRATED, alpha, n, k, float(arr[k - 1]))


def calibrate_checks(
    scores: pd.DataFrame, alphas: Mapping[Check, float], pooled: bool = True
) -> dict[Check, Threshold]:
    """Thresholds for each check in `alphas`.

    `scores` has columns partner, metric and abs_z (training-window |standardised residual|),
    restricted to the partners being calibrated. Pooled mode draws each check's sample from every
    partner's scores for the same metric; unpooled mode uses only the check's own partner.
    """
    by_check = {
        key: group["abs_z"].to_numpy() for key, group in scores.groupby(["partner", "metric"])
    }
    by_metric = {metric: group["abs_z"].to_numpy() for metric, group in scores.groupby("metric")}
    out: dict[Check, Threshold] = {}
    for check in sorted(alphas):
        partner, metric = check
        sample = (
            by_metric.get(metric, np.array([])) if pooled else by_check.get(check, np.array([]))
        )
        out[check] = conformal_threshold(sample, alphas[check])
    return out
