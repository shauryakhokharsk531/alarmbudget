import pandas as pd
import pytest

from alarmbudget.metrics import compute_metrics

RATES = [100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0, None, None]


def fixture_rows(rates=RATES, day="2026-02-02"):
    n = len(rates)
    return pd.DataFrame(
        {
            "partner": ["p"] * n,
            "partition_date": pd.to_datetime([day] * n),
            "row_no": range(n),
            "hotel_id": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            "room_type": ["a", "b", None, "a", "b", "a", "b", "a", None, None],
            "rate": rates,
            "currency": ["USD"] * n,
            "availability": [0, 0, 0, 5, 5, 5, 5, 5, 5, 5],
            "stay_date": ["2026-03-01"] * n,
        }
    )


def test_hand_computed_metrics_for_ten_rows():
    out = compute_metrics(fixture_rows()).iloc[0]
    assert out["row_count"] == 10
    assert out["null_rate_room_type"] == pytest.approx(0.3)
    assert out["null_rate_rate"] == pytest.approx(0.2)
    assert out["distinct_hotels"] == 5
    assert out["median_rate"] == pytest.approx(135.0)
    assert out["share_zero_availability"] == pytest.approx(0.3)
    assert out["modal_decimals"] == 0


def test_modal_decimals_counts_decimal_places():
    rates = [10.25, 11.5, 12.75, 13.0, 14.1, 15.0, 16.25, 17.5, 18.99, 19.0]
    assert compute_metrics(fixture_rows(rates)).iloc[0]["modal_decimals"] == 2


def test_checksum_depends_on_content_and_not_on_the_date():
    a = compute_metrics(fixture_rows())["checksum"].iloc[0]
    same = compute_metrics(fixture_rows(day="2026-02-03"))["checksum"].iloc[0]
    changed = compute_metrics(fixture_rows([*RATES[:-3], 1.0, None, None]))["checksum"].iloc[0]
    assert a == same
    assert a != changed


def test_one_row_per_partition_sorted_by_partner_and_date():
    frames = [fixture_rows(day="2026-02-03"), fixture_rows(day="2026-02-02")]
    other = fixture_rows()
    other["partner"] = "a"
    out = compute_metrics(pd.concat([*frames, other], ignore_index=True))
    assert list(zip(out["partner"], out["date"].dt.strftime("%m-%d"), strict=True)) == [
        ("a", "02-02"),
        ("p", "02-02"),
        ("p", "02-03"),
    ]
