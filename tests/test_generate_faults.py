import numpy as np
import pandas as pd
import pytest

from alarmbudget.config import FAULT_KINDS, REPLAY_END, REPLAY_START
from alarmbudget.faults import Fault, inject_faults, schedule_faults
from alarmbudget.generate import PARTNERS, generate_rows, late_partner
from alarmbudget.metrics import compute_metrics

CURRENCIES = {p.name: p.currency for p in PARTNERS}
CALIBRATED = [p.name for p in PARTNERS if p.name != late_partner()]


def day_rows(rows, partner, date):
    return rows[(rows["partner"] == partner) & (rows["partition_date"] == pd.Timestamp(date))]


def test_generation_is_deterministic_and_seed_dependent():
    a, b, c = generate_rows(1, 20), generate_rows(1, 20), generate_rows(2, 20)
    pd.testing.assert_frame_equal(a, b)
    assert not a["rate"].equals(c["rate"])


def test_partners_dates_and_currencies(rows):
    assert rows["partner"].nunique() == 12
    assert rows["partition_date"].min() == pd.Timestamp("2025-11-01")
    assert rows["partition_date"].max() == REPLAY_END
    assert set(CURRENCIES.values()) == {"USD", "GBP", "JPY"}
    assert (rows.groupby("partner")["currency"].nunique() == 1).all()


def test_late_partner_starts_on_2026_03_17_with_15_training_days(rows):
    late = rows[rows["partner"] == late_partner()]
    assert late["partition_date"].min() == pd.Timestamp("2026-03-17")
    assert late[late["partition_date"] <= "2026-03-31"]["partition_date"].nunique() == 15


def test_weekend_files_are_much_smaller(metrics):
    m = metrics[metrics["partner"] == "alder"].copy()
    weekend = m[m["date"].dt.day_of_week >= 5]["row_count"].mean()
    weekday = m[m["date"].dt.day_of_week < 5]["row_count"].mean()
    assert 0.55 < weekend / weekday < 0.75


def test_usd_partners_share_the_legitimate_availability_surge(metrics):
    day = metrics[metrics["date"] == "2026-02-16"].set_index("partner")
    assert (day.loc[["alder", "birch", "cedar", "dogwood"], "share_zero_availability"] > 0.2).all()
    assert (day.loc[["elm", "ironwood"], "share_zero_availability"] < 0.2).all()


def test_jpy_rates_are_whole_units_and_others_have_cents(rows):
    jpy = rows[rows["currency"] == "JPY"]["rate"].dropna()
    assert (jpy == np.rint(jpy)).all()
    usd = rows[(rows["currency"] == "USD")]["rate"].dropna()
    assert (usd != np.rint(usd)).mean() > 0.9


def test_schedule_has_eight_per_kind_without_adjacent_days():
    faults = schedule_faults(5, CALIBRATED, CURRENCIES)
    assert len(faults) == 48
    for kind in FAULT_KINDS:
        assert sum(f.kind == kind for f in faults) == 8
    assert all(REPLAY_START <= f.date <= REPLAY_END for f in faults)
    by_partner = {}
    for f in faults:
        by_partner.setdefault(f.partner, []).append(f.date)
    for dates in by_partner.values():
        diffs = np.diff(sorted(d.value for d in dates)) / 86_400e9
        assert (diffs >= 2).all()


def test_schedule_is_reproducible_and_skips_whole_unit_partners_for_precision_loss():
    a = schedule_faults(5, CALIBRATED, CURRENCIES)
    assert a == schedule_faults(5, CALIBRATED, CURRENCIES)
    assert a != schedule_faults(6, CALIBRATED, CURRENCIES)
    assert all(CURRENCIES[f.partner] != "JPY" for f in a if f.kind == "precision_loss")
    assert late_partner() not in {f.partner for f in a}


@pytest.fixture(scope="module")
def faulted(rows):
    date = "2026-04-14"
    prev = "2026-04-13"
    faults = [
        Fault(kind, partner, pd.Timestamp(date))
        for kind, partner in zip(
            FAULT_KINDS, ["alder", "birch", "cedar", "dogwood", "elm", "fir"], strict=True
        )
    ]
    return date, prev, faults, inject_faults(rows, faults, seed=3)


def test_currency_switch_multiplies_rates_by_100(rows, faulted):
    date, _, _, out = faulted
    before, after = day_rows(rows, "alder", date), day_rows(out, "alder", date)
    np.testing.assert_allclose(after["rate"].to_numpy(), before["rate"].to_numpy() * 100)


def test_duplicated_file_doubles_rows_and_keeps_hotels(rows, faulted):
    date, _, _, out = faulted
    before, after = day_rows(rows, "birch", date), day_rows(out, "birch", date)
    assert len(after) == 2 * len(before)
    assert after["hotel_id"].nunique() == before["hotel_id"].nunique()
    assert after["row_no"].is_unique


def test_truncated_file_keeps_first_30_percent(rows, faulted):
    date, _, _, out = faulted
    before, after = day_rows(rows, "cedar", date), day_rows(out, "cedar", date)
    assert len(after) == int(round(0.3 * len(before)))
    pd.testing.assert_frame_equal(
        after.reset_index(drop=True), before.iloc[: len(after)].reset_index(drop=True)
    )


def test_null_flood_reaches_40_percent_room_type_nulls(rows, faulted):
    date, _, _, out = faulted
    after = day_rows(out, "dogwood", date)
    assert after["room_type"].isna().mean() == pytest.approx(0.4, abs=1 / len(after))
    np.testing.assert_array_equal(
        after["rate"].to_numpy(), day_rows(rows, "dogwood", date)["rate"].to_numpy()
    )


def test_precision_loss_rounds_rates_to_whole_units(rows, faulted):
    date, _, _, out = faulted
    after = day_rows(out, "elm", date)["rate"].dropna()
    assert (after == np.rint(after)).all()
    assert compute_metrics(day_rows(out, "elm", date)).iloc[0]["modal_decimals"] == 0


def test_stale_resend_repeats_previous_day_content(rows, faulted):
    date, prev, _, out = faulted
    m = compute_metrics(pd.concat([day_rows(out, "fir", prev), day_rows(out, "fir", date)]))
    assert m["checksum"].nunique() == 1
    assert list(m["date"].dt.strftime("%Y-%m-%d")) == [prev, date]


def test_untouched_partitions_are_identical(rows, faulted):
    _, _, _, out = faulted
    assert len(out) != len(rows)
    clean = day_rows(rows, "kauri", "2026-04-14").reset_index(drop=True)
    pd.testing.assert_frame_equal(
        day_rows(out, "kauri", "2026-04-14").reset_index(drop=True), clean
    )
    assert out.equals(
        out.sort_values(["partner", "partition_date", "row_no"]).reset_index(drop=True)
    )
