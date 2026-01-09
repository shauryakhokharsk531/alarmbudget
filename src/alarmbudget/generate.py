"""Synthetic partner feeds: daily rate-and-availability files for twelve channel managers.

Everything is drawn from seeded generators. Realistic properties built in:

* weekend files are 35% smaller than weekday files and Mondays run 10% above Tuesday to Friday;
* each partner has a mild growth trend in file size and a slow upward drift in rates (season);
* the metric-level latent noise (file size, market rate level, null shares, sold-out share) is
  Student-t with 3 degrees of freedom, so the tails are heavy;
* partners bill in USD, GBP or JPY (JPY rates are whole units);
* the USD partners push a legitimate sold-out surge on 2026-02-16, inside the calibration window;
* one partner is onboarded on 2026-03-17 and has 15 training days.

Faults are not injected here; see :mod:`alarmbudget.faults`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alarmbudget.config import (
    HISTORY_START,
    REPLAY_END,
    SCHEMA_SIGNATURE,
)

ROOM_TYPES = np.array(["standard", "deluxe", "suite", "family"], dtype=object)
ROOM_FACTORS = np.array([1.0, 1.35, 1.9, 1.5])
ROOM_PROBS = np.array([0.45, 0.30, 0.10, 0.15])

SURGE_DATE = pd.Timestamp("2026-02-16")
SURGE_ZERO_SHARE = 0.35
LATE_ONBOARDING = pd.Timestamp("2026-03-17")
WEEKEND_FACTOR = 0.65
MONDAY_FACTOR = 1.10
T_CLIP = 20.0


@dataclass(frozen=True)
class Partner:
    name: str
    currency: str
    start: pd.Timestamp = HISTORY_START


PARTNERS: tuple[Partner, ...] = (
    Partner("alder", "USD"),
    Partner("birch", "USD"),
    Partner("cedar", "USD"),
    Partner("dogwood", "USD"),
    Partner("elm", "GBP"),
    Partner("fir", "GBP"),
    Partner("ginkgo", "GBP"),
    Partner("hazel", "GBP"),
    Partner("ironwood", "JPY"),
    Partner("juniper", "JPY"),
    Partner("kauri", "JPY"),
    Partner("linden", "USD", LATE_ONBOARDING),
)

_BASE_RATE = {"USD": 140.0, "GBP": 115.0, "JPY": 16000.0}


def partner_names() -> list[str]:
    return [p.name for p in PARTNERS]


def late_partner() -> str:
    """The partner onboarded inside the calibration window."""
    return next(p.name for p in PARTNERS if p.start > HISTORY_START)


def _t3(rng: np.random.Generator) -> float:
    return float(np.clip(rng.standard_t(3), -T_CLIP, T_CLIP))


def _weekday_factor(day: pd.Timestamp) -> float:
    if day.day_of_week >= 5:
        return WEEKEND_FACTOR
    if day.day_of_week == 0:
        return MONDAY_FACTOR
    return 1.0


def _partner_rows(
    index: int, partner: Partner, seed: int, rows_per_partition: int
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng([seed, index])
    hotels = int(rng.integers(45, 90))
    base_rows = rows_per_partition * float(rng.uniform(0.8, 1.2))
    growth = float(rng.uniform(0.0003, 0.0009))
    rate_drift = float(rng.uniform(0.0004, 0.0010))
    null_room = float(rng.uniform(0.03, 0.07))
    null_rate = float(rng.uniform(0.02, 0.05))
    zero_share = float(rng.uniform(0.05, 0.10))
    hotel_rates = _BASE_RATE[partner.currency] * np.exp(rng.normal(0.0, 0.35, hotels))
    whole_units = partner.currency == "JPY"

    days = pd.date_range(partner.start, REPLAY_END, freq="D")
    cols: dict[str, list[np.ndarray]] = {
        k: []
        for k in (
            "day_no",
            "row_no",
            "hotel_id",
            "room_type",
            "rate",
            "availability",
            "stay_offset",
        )
    }
    for day_no, day in enumerate(days):
        age = (day - HISTORY_START).days
        n = max(
            8,
            int(
                round(
                    base_rows * _weekday_factor(day) * (1 + growth * age) * np.exp(0.03 * _t3(rng))
                )
            ),
        )
        p_room = float(np.clip(null_room * np.exp(0.14 * _t3(rng)), 0.0, 0.5))
        p_rate = float(np.clip(null_rate * np.exp(0.22 * _t3(rng)), 0.0, 0.5))
        p_zero = float(np.clip(zero_share + 0.012 * _t3(rng), 0.0, 0.9))
        if partner.currency == "USD" and day == SURGE_DATE:
            p_zero = SURGE_ZERO_SHARE
        market = float(np.exp(0.015 * _t3(rng) + rate_drift * age))

        hotel = rng.integers(0, hotels, n)
        room = rng.choice(len(ROOM_TYPES), size=n, p=ROOM_PROBS)
        rate = hotel_rates[hotel] * ROOM_FACTORS[room] * market * np.exp(rng.normal(0.0, 0.03, n))
        rate = np.rint(rate) if whole_units else np.round(rate, 2)
        rate = np.where(rng.random(n) < p_rate, np.nan, rate)
        room_type = np.where(rng.random(n) < p_room, None, ROOM_TYPES[room])
        availability = np.where(rng.random(n) < p_zero, 0, rng.integers(1, 15, n))

        cols["day_no"].append(np.full(n, day_no, dtype=np.int32))
        cols["row_no"].append(np.arange(n, dtype=np.int32))
        cols["hotel_id"].append(hotel + 1000 * (index + 1))
        cols["room_type"].append(room_type)
        cols["rate"].append(rate)
        cols["availability"].append(availability.astype(np.int32))
        cols["stay_offset"].append(rng.integers(0, 90, n).astype(np.int32))

    out = {k: np.concatenate(v) for k, v in cols.items()}
    day_values = days.values.astype("datetime64[D]")
    out["partition_date"] = day_values[out.pop("day_no")]
    return out


def generate_rows(seed: int, rows_per_partition: int = 100) -> pd.DataFrame:
    """All partner files for 2025-11-01..2026-05-30 as one table, clean of faults.

    Sorted by (partner, partition_date, row_no). `rows_per_partition` is the weekday average
    before partner scaling; tests pass smaller values.
    """
    frames = []
    for index, partner in enumerate(PARTNERS):
        data = _partner_rows(index, partner, seed, rows_per_partition)
        stay = (data["partition_date"] + data["stay_offset"].astype("timedelta64[D]")).astype(str)
        frames.append(
            pd.DataFrame(
                {
                    "partner": np.full(len(stay), partner.name, dtype=object),
                    "partition_date": data["partition_date"].astype("datetime64[ns]"),
                    "row_no": data["row_no"],
                    "hotel_id": data["hotel_id"].astype("int64"),
                    "room_type": data["room_type"],
                    "rate": data["rate"],
                    "currency": np.full(len(stay), partner.currency, dtype=object),
                    "availability": data["availability"],
                    "stay_date": stay.astype(object),
                    "schema_signature": np.full(len(stay), SCHEMA_SIGNATURE, dtype=object),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
