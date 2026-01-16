import numpy as np
import pandas as pd
import pytest

from alarmbudget.config import METRICS
from alarmbudget.residuals import standardise, training_scales, transform, weekday_residuals


def weekly_metrics(days=120, partner="p", start="2025-11-01", noise=None):
    dates = pd.date_range(start, periods=days, freq="D")
    base = np.array([100, 110, 120, 130, 140, 70, 65], dtype=float)
    frame = pd.DataFrame({"partner": partner, "date": dates})
    for metric in METRICS:
        frame[metric] = (
            base[dates.day_of_week] / 1000
            if "null" in metric or "share" in metric
            else base[dates.day_of_week]
        )
    if noise is not None:
        frame["row_count"] = frame["row_count"] + noise
    return frame


def test_pure_weekly_pattern_has_zero_residuals():
    out = weekday_residuals(weekly_metrics())
    valid = out.dropna(subset=["residual"])
    assert len(valid) > 0
    assert (valid["residual"].abs() < 1e-12).all()


def test_residual_uses_median_of_same_weekday_over_previous_weeks():
    m = weekly_metrics()
    m.loc[m["date"] == pd.Timestamp("2026-01-05"), "row_count"] = 500.0
    out = weekday_residuals(m)
    row = out[(out["metric"] == "row_count") & (out["date"] == "2026-01-05")].iloc[0]
    assert row["residual"] == pytest.approx(np.log(500.0) - np.log(100.0))
    # a spike moves the baseline of later weeks by nothing: the median ignores one outlier
    later = out[(out["metric"] == "row_count") & (out["date"] == "2026-01-12")].iloc[0]
    assert later["residual"] == pytest.approx(0.0, abs=1e-12)


def test_shares_stay_on_the_raw_scale_and_counts_on_log_scale():
    assert transform("row_count", pd.Series([np.e]))[0] == pytest.approx(1.0)
    assert transform("null_rate_rate", pd.Series([0.25]))[0] == 0.25
    assert np.isnan(transform("median_rate", pd.Series([0.0]))[0])


def test_scale_is_mad_times_1_4826():
    rng = np.random.default_rng(1)
    m = weekly_metrics(days=150, noise=rng.normal(0, 3, 150))
    res = weekday_residuals(m)
    scales = training_scales(res, pd.Timestamp("2026-01-01"), pd.Timestamp("2026-03-31"))
    row = scales[scales["metric"] == "row_count"].iloc[0]
    window = res[
        (res["metric"] == "row_count")
        & (res["date"] >= "2026-01-01")
        & (res["date"] <= "2026-03-31")
    ]["residual"].dropna()
    expected = 1.4826 * np.median(np.abs(window - np.median(window)))
    assert row["scale"] == pytest.approx(expected)
    assert row["status"] == "calibratable"


def test_fewer_than_28_training_days_is_uncalibratable():
    m = weekly_metrics(days=170)
    short = m[m["date"] >= "2026-03-17"].copy()
    short["partner"] = "late"
    scales = training_scales(weekday_residuals(pd.concat([m, short], ignore_index=True)))
    late = scales[scales["partner"] == "late"]
    assert set(late["status"]) == {"uncalibratable"}
    assert (late["train_days"] == 15).all()
    assert "15 training days" in late["reason"].iloc[0]


def test_zero_scale_is_uncalibratable_with_reason():
    scales = training_scales(weekday_residuals(weekly_metrics()))
    assert set(scales["status"]) == {"uncalibratable"}
    assert set(scales["reason"]) == {"zero residual scale"}


def test_standardise_handles_zero_scale():
    r = pd.Series([0.0, 2.0, 3.0])
    s = pd.Series([0.0, 0.0, 1.5])
    out = standardise(r, s)
    assert out[0] == 0.0 and np.isnan(out[1]) and out[2] == 2.0
