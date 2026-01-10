"""Acceptance tests over 10 seeds of the full-size synthetic feeds (about 40 seconds)."""

import pytest

from alarmbudget.backtest import conformal_label, format_backtest, run_backtest

SEEDS = range(10)


@pytest.fixture(scope="module")
def result():
    return run_backtest(SEEDS, budgets=(1.0, 3.0))


def per_week(result, method):
    return float(result.false_alarms.set_index("method").loc[method, "per_week"])


def rate(result, fault, method):
    d = result.detection
    return float(d[(d["fault"] == fault) & (d["method"] == method)]["rate"].iloc[0])


@pytest.mark.parametrize("budget", [1.0, 3.0])
def test_clean_false_alarms_stay_within_1_3_times_the_budget(result, budget):
    assert per_week(result, conformal_label(budget)) <= 1.3 * budget


def test_naive_baselines_exceed_the_budget_on_the_same_clean_data(result):
    assert per_week(result, "3-sigma") >= 3.0
    assert per_week(result, "min-max") > 1.0


@pytest.mark.parametrize(
    "fault,floor",
    [
        ("currency_switch", 1.0),
        ("duplicated_file", 1.0),
        ("truncated_file", 0.95),
        ("null_flood", 0.90),
        ("stale_resend", 1.0),
        ("precision_loss", 1.0),
    ],
)
def test_conformal_detection_over_ten_seeds(result, fault, floor):
    assert rate(result, fault, conformal_label(1.0)) >= floor


def test_every_fault_type_is_injected_eighty_times(result):
    assert set(result.detection["injected"]) == {80}
    assert result.faults_per_seed == 48


def test_baselines_miss_the_deterministic_faults(result):
    assert rate(result, "stale_resend", "3-sigma") < 0.2
    assert rate(result, "precision_loss", "3-sigma") < 0.2


def test_report_table_lists_every_method_and_fault(result):
    text = format_backtest(result)
    for token in ("conformal B=1", "3-sigma", "min-max", "precision_loss", "false alarms per week"):
        assert token in text
