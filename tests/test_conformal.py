import numpy as np
import pytest

from alarmbudget.conformal import (
    CALIBRATED,
    UNCALIBRATABLE,
    calibrate_checks,
    conformal_rank,
    conformal_threshold,
)


def test_rank_known_answers():
    assert conformal_rank(19, 0.05) == 19
    assert conformal_rank(99, 0.1) == 90
    assert conformal_rank(10, 0.05) == 11


def test_threshold_at_maximum_rank_is_the_sample_maximum():
    scores = np.arange(1.0, 20.0)
    t = conformal_threshold(scores, 0.05)
    assert (t.status, t.k, t.n, t.value) == (CALIBRATED, 19, 19, 19.0)


def test_too_few_scores_is_uncalibratable_not_clipped():
    t = conformal_threshold(np.arange(10.0), 0.05)
    assert t.status == UNCALIBRATABLE
    assert t.k == 11 and t.n == 10 and t.value is None
    assert not t.calibrated


def test_threshold_is_the_kth_smallest_score():
    scores = np.arange(1.0, 100.0)[::-1]
    t = conformal_threshold(scores, 0.1)
    assert t.k == 90 and t.value == 90.0


def test_nan_scores_are_dropped_before_ranking():
    scores = np.array([np.nan, 1.0, 2.0, 3.0, np.nan] + [0.5] * 15)
    assert conformal_threshold(scores, 0.05).n == 18


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.2, 1.5])
def test_alpha_outside_unit_interval_is_rejected(alpha):
    with pytest.raises(ValueError):
        conformal_rank(10, alpha)


def test_empirical_exceedance_is_at_most_alpha():
    rng = np.random.default_rng(3)
    alpha, trials, exceed = 0.1, 4000, 0
    for _ in range(trials):
        draw = np.abs(rng.standard_t(3, size=40))
        t = conformal_threshold(draw[:39], alpha)
        exceed += draw[39] > t.value
    assert exceed / trials <= alpha + 0.02


def test_pooled_mode_uses_every_partner_and_unpooled_only_its_own():
    import pandas as pd

    scores = pd.DataFrame(
        {
            "partner": ["a"] * 19 + ["b"] * 19,
            "metric": ["m"] * 38,
            "abs_z": list(np.arange(1.0, 20.0)) + list(np.arange(21.0, 40.0)),
        }
    )
    alphas = {("a", "m"): 0.05}
    own = calibrate_checks(scores, alphas, pooled=False)[("a", "m")]
    shared = calibrate_checks(scores, alphas, pooled=True)[("a", "m")]
    assert (own.n, own.value) == (19, 19.0)
    assert shared.n == 38 and shared.k == 38 and shared.value == 39.0
