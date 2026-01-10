"""Plain-text summaries for the command line."""

from __future__ import annotations

import pandas as pd

from alarmbudget.config import METRICS
from alarmbudget.pipeline import Calibration


def format_calibration(cal: Calibration) -> str:
    mode = "pooled across partners" if cal.pooled else "per partner (unpooled)"
    allocations = sorted(cal.allocations.items())
    partners = sorted({p for (p, _), _ in allocations})
    all_partners = sorted(cal.scales["partner"].unique())
    usable = [t for t in cal.thresholds.values() if t.calibrated]
    lines = [
        f"calibration: budget {cal.budget:g} expected false alarms per week, {mode}",
        f"partners calibrated: {len(partners)} of {len(all_partners)}",
        f"daily checks in the allocation: {len(allocations)}",
    ]
    if allocations:
        a = allocations[0][1]
        lines.append(
            f"alpha_i = {a.alpha:.6f} (1/{1 / a.alpha:.0f}), weekly share {a.weekly:.6f} per check"
        )
    lines.append(f"checks with a conformal threshold: {len(usable)} of {len(allocations)}")
    if cal.pooled:
        lines.append("pooled sample size per metric (training residuals):")
        for metric in METRICS:
            lines.append(f"  {metric:<24}{cal.pooled_n.get(metric, 0):>6}")
    else:
        sizes = sorted({t.n for t in cal.thresholds.values()})
        lines.append("sample size per check (training residuals): " + ", ".join(map(str, sizes)))
    lines.append("thresholds |z| (distinct values per metric, first three):")
    for metric in METRICS:
        values = sorted(
            {
                round(t.value, 2)
                for (p, m), t in cal.thresholds.items()
                if m == metric and t.value is not None
            }
        )
        shown = ", ".join(f"{v:.2f}" for v in values[:3]) or "none"
        lines.append(f"  {metric:<24}{shown}")
    unusable = cal.unusable()
    lines.append(f"uncalibratable checks: {len(unusable)}")
    for partner, metric, reason in unusable[: len(METRICS) * 2]:
        lines.append(f"  {partner}/{metric}: {reason}")
    if len(unusable) > len(METRICS) * 2:
        lines.append(f"  ... and {len(unusable) - len(METRICS) * 2} more")
    return "\n".join(lines)


def format_alerts(alerts: pd.DataFrame, date: pd.Timestamp) -> str:
    lines = [f"check {date.date()}: {len(alerts)} alert(s)"]
    for row in alerts.itertuples(index=False):
        lines.append(f"  {row.partner:<10}{row.kind:<10}{row.check:<26}{row.detail}")
    return "\n".join(lines)
