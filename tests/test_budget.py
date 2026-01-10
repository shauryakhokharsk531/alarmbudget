import pytest

from alarmbudget.budget import Allocation, allocate, partner_weights, validate_allocation
from alarmbudget.config import METRICS

CHECKS = [(f"p{i:02d}", m) for i in range(11) for m in METRICS]


def test_uniform_allocation_over_66_checks_gives_one_over_462():
    alloc = allocate(1.0, CHECKS)
    assert len(alloc) == 66
    for a in alloc.values():
        assert a.alpha == pytest.approx(1 / 462, rel=1e-12)
    assert abs(sum(a.weekly for a in alloc.values()) - 1.0) < 1e-12


def test_weighted_allocation_is_proportional_to_weights():
    weights = {c: (3.0 if c[0] == "p00" else 1.0) for c in CHECKS}
    alloc = allocate(2.0, CHECKS, weights)
    heavy, light = alloc[("p00", METRICS[0])], alloc[("p01", METRICS[0])]
    assert heavy.weekly == pytest.approx(3 * light.weekly, rel=1e-12)
    assert abs(sum(a.weekly for a in alloc.values()) - 2.0) < 1e-12
    assert heavy.alpha == pytest.approx(heavy.weekly / 7, rel=1e-12)


def test_partner_weights_expand_priorities_with_default_one():
    w = partner_weights(CHECKS[:7], {"p00": 4.0})
    assert w[("p00", METRICS[0])] == 4.0
    assert w[("p00", METRICS[5])] == 4.0
    assert w[("p01", METRICS[0])] == 1.0


def test_validation_rejects_allocations_that_do_not_sum_to_budget():
    bad = {("a", "m"): Allocation(("a", "m"), 0.4, 0.4 / 7)}
    with pytest.raises(ValueError, match="sum"):
        validate_allocation(1.0, bad)


@pytest.mark.parametrize(
    "budget,checks",
    [(0.0, [("a", "m")]), (-1.0, [("a", "m")]), (1.0, []), (1.0, [("a", "m"), ("a", "m")])],
)
def test_invalid_inputs_raise(budget, checks):
    with pytest.raises(ValueError):
        allocate(budget, checks)


def test_non_positive_weight_and_impossible_level_raise():
    with pytest.raises(ValueError, match="weights"):
        allocate(1.0, [("a", "m")], {("a", "m"): 0.0})
    with pytest.raises(ValueError, match="probability"):
        allocate(10.0, [("a", "m")])
