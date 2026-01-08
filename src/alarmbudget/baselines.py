"""The two naive threshold generators the conformal checks are compared with.

Both are fitted on the raw metric over the training window:

* `3-sigma`: training mean plus or minus three sample standard deviations;
* `min-max`: the observed training minimum and maximum.
"""

from __future__ import annotations

import pandas as pd

from alarmbudget.config import METRICS, TRAIN_END, TRAIN_START

THREE_SIGMA = "3-sigma"
MIN_MAX = "min-max"
METHODS = (THREE_SIGMA, MIN_MAX)


def fit_baselines(
    metrics: pd.DataFrame,
    partners: list[str],
    start: pd.Timestamp = TRAIN_START,
    end: pd.Timestamp = TRAIN_END,
) -> pd.DataFrame:
    """Per (partner, metric) training mean, sd, 3-sigma bounds, min and max."""
    window = metrics[
        (metrics["date"] >= start) & (metrics["date"] <= end) & metrics["partner"].isin(partners)
    ]
    rows = []
    for partner, group in window.groupby("partner", sort=True):
        for metric in METRICS:
            values = group[metric].astype(float)
            mean = float(values.mean())
            sd = float(values.std(ddof=1))
            rows.append(
                {
                    "partner": partner,
                    "metric": metric,
                    "mean": mean,
                    "sd": sd,
                    "sigma_low": mean - 3 * sd,
                    "sigma_high": mean + 3 * sd,
                    "minimum": float(values.min()),
                    "maximum": float(values.max()),
                }
            )
    return pd.DataFrame(rows)


def baseline_alerts(
    bounds: pd.DataFrame, metrics: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """Alerts of both baselines on [start, end]: partner, date, metric, method, value."""
    window = metrics[(metrics["date"] >= start) & (metrics["date"] <= end)]
    long = window.melt(
        id_vars=["partner", "date"], value_vars=list(METRICS), var_name="metric", value_name="value"
    )
    joined = long.merge(bounds, on=["partner", "metric"], how="inner")
    sigma = joined[
        (joined["value"] < joined["sigma_low"]) | (joined["value"] > joined["sigma_high"])
    ]
    minmax = joined[(joined["value"] < joined["minimum"]) | (joined["value"] > joined["maximum"])]
    out = pd.concat(
        [sigma.assign(method=THREE_SIGMA), minmax.assign(method=MIN_MAX)], ignore_index=True
    )[["partner", "date", "metric", "method", "value"]]
    return out.sort_values(["method", "partner", "metric", "date"]).reset_index(drop=True)
