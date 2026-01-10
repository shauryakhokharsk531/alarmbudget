"""Weekday-adjusted residuals and their robust standardisation.

For one partner and metric, with `x` the transformed value (log for counts and rates, raw for
shares), the residual on day `t` is `x[t]` minus the median of `x` on the same weekday over the
previous eight weeks. The residual is divided by `1.4826 * MAD` of the partner-metric's residuals
over the training window, so a standardised residual of 5 means five robust standard deviations
whatever the metric or partner.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alarmbudget.config import (
    DAYS_PER_WEEK,
    LOG_METRICS,
    LOOKBACK_WEEKS,
    MAD_TO_SIGMA,
    METRICS,
    MIN_LOOKBACK_WEEKS,
    MIN_TRAIN_DAYS,
    TRAIN_END,
    TRAIN_START,
)

RESIDUAL_COLUMNS = ("partner", "metric", "date", "value", "baseline", "residual")


def transform(metric: str, values: pd.Series) -> pd.Series:
    """Log scale for counts and rates, identity for shares. Non-positive values become NaN."""
    values = values.astype(float)
    if metric in LOG_METRICS:
        return np.log(values.where(values > 0))
    return values


def weekday_residuals(
    metrics: pd.DataFrame,
    lookback_weeks: int = LOOKBACK_WEEKS,
    min_lookback_weeks: int = MIN_LOOKBACK_WEEKS,
) -> pd.DataFrame:
    """Residuals for every (partner, metric, date), sorted by that key.

    `baseline` is the median of the same weekday over the previous `lookback_weeks` weeks (on the
    transformed scale); the residual is NaN when fewer than `min_lookback_weeks` of them exist.
    """
    frames = []
    for partner, group in metrics.groupby("partner", sort=True):
        group = group.set_index("date").sort_index()
        full_index = pd.date_range(group.index.min(), group.index.max(), freq="D")
        for metric in METRICS:
            observed = group[metric].reindex(full_index)
            x = transform(metric, observed)
            lags = pd.concat(
                [x.shift(DAYS_PER_WEEK * k) for k in range(1, lookback_weeks + 1)], axis=1
            )
            baseline = lags.median(axis=1)
            residual = (x - baseline).where(lags.count(axis=1) >= min_lookback_weeks)
            frame = pd.DataFrame(
                {
                    "partner": partner,
                    "metric": metric,
                    "date": full_index,
                    "value": observed.to_numpy(),
                    "baseline": baseline.to_numpy(),
                    "residual": residual.to_numpy(),
                }
            )
            frames.append(frame[observed.notna().to_numpy()])
    out = pd.concat(frames, ignore_index=True)
    out["partner"] = out["partner"].astype(object)
    out["metric"] = out["metric"].astype(object)
    return out.sort_values(["partner", "metric", "date"]).reset_index(drop=True)


def training_scales(
    residuals: pd.DataFrame,
    start: pd.Timestamp = TRAIN_START,
    end: pd.Timestamp = TRAIN_END,
    min_train_days: int = MIN_TRAIN_DAYS,
) -> pd.DataFrame:
    """One row per (partner, metric): training days, residual count, MAD scale and status.

    `scale` is `1.4826 * MAD` of the training residuals about their median. Status is
    `calibratable` or `uncalibratable` with the reason in `reason`: fewer than `min_train_days`
    observed days in the window, or a scale of zero.
    """
    window = residuals[(residuals["date"] >= start) & (residuals["date"] <= end)]
    rows = []
    for (partner, metric), group in window.groupby(["partner", "metric"], sort=True):
        resid = group["residual"].dropna().to_numpy()
        train_days = len(group)
        if resid.size:
            mad = float(np.median(np.abs(resid - np.median(resid))))
        else:
            mad = float("nan")
        scale = MAD_TO_SIGMA * mad
        if train_days < min_train_days:
            status, reason = "uncalibratable", f"{train_days} training days < {min_train_days}"
        elif not scale > 0:
            status, reason = "uncalibratable", "zero residual scale"
        else:
            status, reason = "calibratable", ""
        rows.append(
            {
                "partner": partner,
                "metric": metric,
                "train_days": train_days,
                "n_residuals": int(resid.size),
                "scale": scale,
                "status": status,
                "reason": reason,
            }
        )
    out = pd.DataFrame(rows)
    out["partner"] = out["partner"].astype(object)
    out["metric"] = out["metric"].astype(object)
    return out.sort_values(["partner", "metric"]).reset_index(drop=True)


def standardise(residual: pd.Series, scale: pd.Series) -> pd.Series:
    """Divide residuals by their scale; 0 / 0 is 0 and x / 0 is NaN (not comparable)."""
    r = residual.to_numpy(dtype=float)
    s = scale.to_numpy(dtype=float)
    out = np.full(r.shape, np.nan)
    positive = s > 0
    out[positive] = r[positive] / s[positive]
    out[~positive & (r == 0)] = 0.0
    return pd.Series(out, index=residual.index)
