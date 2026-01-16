import pandas as pd
import pytest

from alarmbudget.baselines import baseline_alerts, fit_baselines
from alarmbudget.config import METRICS, REPLAY_END, REPLAY_START
from alarmbudget.generate import late_partner
from alarmbudget.pipeline import Calibration, all_alerts, build_calibration


def test_pooled_budget_one_gives_alpha_one_over_462_for_66_checks(pooled_cal):
    assert len(pooled_cal.allocations) == 66
    assert {p for p, _ in pooled_cal.allocations} == {
        p for p in pooled_cal.scales["partner"] if p != late_partner()
    }
    for a in pooled_cal.allocations.values():
        assert a.alpha == pytest.approx(1 / 462, rel=1e-12)
    assert abs(sum(a.weekly for a in pooled_cal.allocations.values()) - 1.0) < 1e-12


def test_every_pooled_check_is_calibrated(pooled_cal):
    assert all(t.calibrated for t in pooled_cal.thresholds.values())
    assert all(n == 990 for n in pooled_cal.pooled_n.values())


def test_every_unpooled_check_with_90_days_is_uncalibratable(unpooled_cal):
    assert len(unpooled_cal.thresholds) == 66
    for t in unpooled_cal.thresholds.values():
        assert (t.n, t.k, t.calibrated) == (90, 91, False)


def test_late_partner_is_excluded_and_listed(pooled_cal):
    assert all(p != late_partner() for p, _ in pooled_cal.allocations)
    listed = [u for u in pooled_cal.unusable() if u[0] == late_partner()]
    assert [m for _, m, _ in listed] == sorted(METRICS)
    assert all("15 training days" in reason for _, _, reason in listed)
    assert len(pooled_cal.unusable()) == 6


def test_unpooled_lists_every_check_as_unusable(unpooled_cal):
    assert len(unpooled_cal.unusable()) == 72


def test_weights_move_alpha_and_keep_the_sum(metrics, residuals):
    checks = [("alder", m) for m in METRICS]
    weights = {c: 5.0 for c in checks}
    cal = build_calibration(metrics, 2.0, weights=weights, residuals=residuals)
    alder = cal.allocations[("alder", METRICS[0])].alpha
    other = cal.allocations[("birch", METRICS[0])].alpha
    assert alder == pytest.approx(5 * other, rel=1e-12)
    assert abs(sum(a.weekly for a in cal.allocations.values()) - 2.0) < 1e-12


def test_json_round_trip_keeps_thresholds_and_references(pooled_cal):
    back = Calibration.from_json(pooled_cal.to_json())
    assert back.thresholds == pooled_cal.thresholds
    assert back.references == pooled_cal.references
    assert back.allocations == pooled_cal.allocations
    assert back.unusable() == pooled_cal.unusable()


def test_calibration_json_is_standard_json_with_null_for_the_late_scale(pooled_cal):
    import json

    def reject(token):
        raise AssertionError(f"non-standard JSON token {token}")

    doc = json.loads(pooled_cal.to_json(), parse_constant=reject)
    late = [s for s in doc["scales"] if s["partner"] == late_partner()]
    assert late and all(s["scale"] is None for s in late)
    back = Calibration.from_json(pooled_cal.to_json())
    assert back.scales["scale"].isna().sum() == len(late)


def test_alerts_are_sorted_and_identical_across_runs(metrics, residuals, pooled_cal):
    a = all_alerts(pooled_cal, metrics, REPLAY_START, REPLAY_END, residuals)
    b = all_alerts(pooled_cal, metrics, REPLAY_START, REPLAY_END)
    pd.testing.assert_frame_equal(a, b)
    keys = list(zip(a["partner"], a["date"], a["check"], a["kind"], strict=True))
    assert keys == sorted(keys)


def test_uncalibratable_checks_never_alert(metrics, residuals, unpooled_cal):
    alerts = all_alerts(unpooled_cal, metrics, REPLAY_START, REPLAY_END, residuals)
    assert (alerts["kind"] == "rule").all()


def test_baselines_use_training_statistics_only(metrics):
    partners = ["alder"]
    bounds = fit_baselines(metrics, partners)
    row = bounds[bounds["metric"] == "row_count"].iloc[0]
    train = metrics[
        (metrics["partner"] == "alder")
        & (metrics["date"] >= "2026-01-01")
        & (metrics["date"] <= "2026-03-31")
    ]["row_count"]
    assert row["mean"] == pytest.approx(train.mean())
    assert row["sigma_high"] == pytest.approx(train.mean() + 3 * train.std(ddof=1))
    assert (row["minimum"], row["maximum"]) == (train.min(), train.max())
    alerts = baseline_alerts(bounds, metrics, REPLAY_START, REPLAY_END)
    assert set(alerts["method"]) <= {"3-sigma", "min-max"}
    assert set(alerts["partner"]) == {"alder"}
