"""Deterministic checks that need no calibration.

* stale resend: the file checksum equals the previous calendar day's checksum;
* schema change: the column signature differs from the partner's reference signature;
* precision change: the modal count of decimal places in rate differs from the partner's
  reference.

The references are the most common values over the training window.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from alarmbudget.config import TRAIN_END, TRAIN_START

RULE_NAMES = ("stale_resend", "schema_change", "decimals_change")
ALERT_COLUMNS = ("partner", "date", "name", "detail")


@dataclass(frozen=True)
class RuleReference:
    schema_signature: str
    modal_decimals: int | None


def _mode(values: pd.Series):
    counts = values.dropna().value_counts()
    if counts.empty:
        return None
    best = counts[counts == counts.max()]
    return sorted(best.index)[0]


def build_references(
    metrics: pd.DataFrame, start: pd.Timestamp = TRAIN_START, end: pd.Timestamp = TRAIN_END
) -> dict[str, RuleReference]:
    """Reference schema and modal decimals per partner from the days in [start, end]."""
    window = metrics[(metrics["date"] >= start) & (metrics["date"] <= end)]
    out = {}
    for partner, group in window.groupby("partner", sort=True):
        decimals = _mode(group["modal_decimals"])
        out[partner] = RuleReference(
            schema_signature=str(_mode(group["schema_signature"])),
            modal_decimals=None if decimals is None else int(decimals),
        )
    return out


def rule_alerts(
    metrics: pd.DataFrame,
    references: dict[str, RuleReference],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Rule alerts for partitions dated in [start, end], sorted by (partner, date, name)."""
    previous = metrics[["partner", "date", "checksum"]].copy()
    previous["date"] = previous["date"] + pd.Timedelta(days=1)
    merged = metrics.merge(previous, on=["partner", "date"], how="left", suffixes=("", "_prev"))
    merged = merged[(merged["date"] >= start) & (merged["date"] <= end)]
    records = []
    for row in merged.itertuples(index=False):
        ref = references.get(row.partner)
        if isinstance(row.checksum_prev, str) and row.checksum == row.checksum_prev:
            records.append((row.partner, row.date, "stale_resend", "checksum equals previous day"))
        if ref is None:
            continue
        if row.schema_signature != ref.schema_signature:
            records.append((row.partner, row.date, "schema_change", row.schema_signature))
        if (
            ref.modal_decimals is not None
            and not pd.isna(row.modal_decimals)
            and int(row.modal_decimals) != ref.modal_decimals
        ):
            detail = f"modal decimals {int(row.modal_decimals)}, expected {ref.modal_decimals}"
            records.append((row.partner, row.date, "decimals_change", detail))
    out = pd.DataFrame(records, columns=list(ALERT_COLUMNS))
    return out.sort_values(["partner", "date", "name"]).reset_index(drop=True)
