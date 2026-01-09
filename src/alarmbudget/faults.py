"""Fault injectors and a seeded schedule that places them in the replay window.

Each injector rewrites one partner-day file the way a real feed would break:

* `currency_switch`: every rate is multiplied by 100 (minor units sent as major units);
* `duplicated_file`: the file is sent twice back to back;
* `truncated_file`: the file is cut off after the first 30% of its rows;
* `null_flood`: room_type is null on 40% of the rows;
* `precision_loss`: rates are rounded to whole currency units;
* `stale_resend`: the file is yesterday's file again.

Precision loss is only scheduled for partners whose rates have decimals (a whole-unit JPY feed
would be unchanged), and no partner gets faults on adjacent days, so a stale resend always copies
a clean file.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alarmbudget.config import FAULT_KINDS, REPLAY_END, REPLAY_START

TRUNCATED_KEEP = 0.30
NULL_FLOOD_SHARE = 0.40
CURRENCY_FACTOR = 100.0
FAULTS_PER_KIND = 8
WHOLE_UNIT_CURRENCIES = frozenset({"JPY"})


@dataclass(frozen=True, order=True)
class Fault:
    kind: str
    partner: str
    date: pd.Timestamp


def schedule_faults(
    seed: int,
    partners: Sequence[str],
    currencies: dict[str, str],
    per_kind: int = FAULTS_PER_KIND,
    start: pd.Timestamp = REPLAY_START,
    end: pd.Timestamp = REPLAY_END,
) -> list[Fault]:
    """`per_kind` faults of every kind on distinct (partner, day) slots, sorted for stability."""
    rng = np.random.default_rng([seed, 7919])
    days = pd.date_range(start, end, freq="D")
    taken: set[tuple[str, pd.Timestamp]] = set()
    out: list[Fault] = []
    for kind in FAULT_KINDS:
        eligible = [
            p
            for p in sorted(partners)
            if not (kind == "precision_loss" and currencies[p] in WHOLE_UNIT_CURRENCIES)
        ]
        slots = [(p, d) for p in eligible for d in days]
        order = rng.permutation(len(slots))
        chosen = 0
        for i in order:
            partner, day = slots[int(i)]
            near = [(partner, day + pd.Timedelta(days=k)) for k in (-1, 0, 1)]
            if any(slot in taken for slot in near):
                continue
            taken.add((partner, day))
            out.append(Fault(kind, partner, day))
            chosen += 1
            if chosen == per_kind:
                break
    return sorted(out, key=lambda f: (f.date, f.partner, f.kind))


def _renumber(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["row_no"] = np.arange(len(frame), dtype=frame["row_no"].dtype)
    return frame


def _null_flood(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    frame = frame.copy()
    n = len(frame)
    target = int(round(NULL_FLOOD_SHARE * n))
    already = frame["room_type"].isna().to_numpy()
    need = max(0, target - int(already.sum()))
    candidates = np.flatnonzero(~already)
    pick = rng.choice(candidates, size=min(need, candidates.size), replace=False)
    values = frame["room_type"].to_numpy(dtype=object)
    values[pick] = None
    frame["room_type"] = values
    return frame


def _apply(kind: str, frame: pd.DataFrame, previous: pd.DataFrame, rng: np.random.Generator):
    if kind == "currency_switch":
        out = frame.copy()
        out["rate"] = out["rate"] * CURRENCY_FACTOR
        return out
    if kind == "duplicated_file":
        return _renumber(pd.concat([frame, frame], ignore_index=True))
    if kind == "truncated_file":
        return frame.iloc[: int(round(TRUNCATED_KEEP * len(frame)))].copy()
    if kind == "null_flood":
        return _null_flood(frame, rng)
    if kind == "precision_loss":
        out = frame.copy()
        out["rate"] = np.rint(out["rate"])
        return out
    if kind == "stale_resend":
        out = previous.copy()
        out["partition_date"] = frame["partition_date"].iloc[0]
        return out
    raise ValueError(f"unknown fault kind {kind!r}")


def inject_faults(rows: pd.DataFrame, faults: Sequence[Fault], seed: int = 0) -> pd.DataFrame:
    """Return a copy of `rows` with every fault applied to the clean input files.

    Stale resends copy the clean file of the previous day, which exists in `rows` because the
    schedule never places faults on adjacent days of one partner.
    """
    if not faults:
        return rows.copy()
    by_key = {key: g for key, g in rows.groupby(["partner", "partition_date"], sort=False)}
    replaced: dict[tuple[str, pd.Timestamp], pd.DataFrame] = {}
    for i, fault in enumerate(sorted(faults)):
        key = (fault.partner, fault.date)
        previous = by_key.get((fault.partner, fault.date - pd.Timedelta(days=1)))
        if previous is None or key not in by_key:
            raise KeyError(f"no file for {fault.partner} on {fault.date.date()}")
        rng = np.random.default_rng([seed, 104729, i])
        replaced[key] = _apply(fault.kind, by_key[key], previous, rng)
    keep = rows[
        ~pd.Series(list(zip(rows["partner"], rows["partition_date"], strict=True)))
        .isin(list(replaced))
        .to_numpy()
    ]
    out = pd.concat([keep, *replaced.values()], ignore_index=True)
    return out.sort_values(["partner", "partition_date", "row_no"]).reset_index(drop=True)
