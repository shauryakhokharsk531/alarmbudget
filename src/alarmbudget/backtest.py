"""Replay the window after calibration and score every method on false alarms and detection.

For each seed the same synthetic feeds are replayed twice: clean, to count false alarms, and with
a seeded schedule of injected faults, to count detections. A fault is detected by a method when
the method raises any alert for that partner and date, on any metric or rule, so a coincidental
alert on another metric of the same partner and day counts as a catch. The conformal method is
the conformal thresholds plus the deterministic rules; the baselines have no rules.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from alarmbudget.baselines import MIN_MAX, THREE_SIGMA, baseline_alerts, fit_baselines
from alarmbudget.config import FAULT_KINDS, REPLAY_END, REPLAY_START
from alarmbudget.faults import Fault, inject_faults, schedule_faults
from alarmbudget.generate import PARTNERS, generate_rows
from alarmbudget.metrics import compute_metrics
from alarmbudget.pipeline import all_alerts, build_calibration
from alarmbudget.residuals import weekday_residuals

DEFAULT_BUDGETS = (1.0, 3.0)


def conformal_label(budget: float) -> str:
    return f"conformal B={budget:g}"


@dataclass(frozen=True)
class BacktestResult:
    seeds: int
    weeks: float
    faults_per_seed: int
    false_alarms: pd.DataFrame  # method, per_week
    detection: pd.DataFrame  # fault, method, injected, detected, rate

    def methods(self) -> list[str]:
        return list(self.false_alarms["method"])


def _detected(alerts: pd.DataFrame, fault: Fault) -> bool:
    if alerts.empty:
        return False
    return bool(((alerts["partner"] == fault.partner) & (alerts["date"] == fault.date)).any())


def _method_alerts(
    metrics: pd.DataFrame,
    residuals: pd.DataFrame,
    budgets: Sequence[float],
    partners: list[str],
    bounds: pd.DataFrame,
    pooled: bool,
) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for budget in budgets:
        cal = build_calibration(metrics, budget, pooled)
        out[conformal_label(budget)] = all_alerts(cal, metrics, residuals=residuals)
    base = baseline_alerts(bounds, metrics, REPLAY_START, REPLAY_END)
    for method in (THREE_SIGMA, MIN_MAX):
        out[method] = base[base["method"] == method]
    return out


def run_backtest(
    seeds: Sequence[int],
    budgets: Sequence[float] = DEFAULT_BUDGETS,
    rows_per_partition: int = 100,
    pooled: bool = True,
) -> BacktestResult:
    """Backtest every seed and average false alarms per week; sum detections over seeds."""
    days = (REPLAY_END - REPLAY_START).days + 1
    weeks = days / 7
    currencies = {p.name: p.currency for p in PARTNERS}
    false_alarm_totals: dict[str, int] = {}
    injected = {k: 0 for k in FAULT_KINDS}
    detected: dict[tuple[str, str], int] = {}
    n_faults = 0
    for seed in seeds:
        rows = generate_rows(seed, rows_per_partition)
        clean = compute_metrics(rows)
        clean_res = weekday_residuals(clean)
        cal = build_calibration(clean, budgets[0], pooled, residuals=clean_res)
        partners = sorted({p for p, _ in cal.allocations})
        faults = schedule_faults(seed, partners, currencies)
        n_faults = len(faults)
        bounds = fit_baselines(clean, partners)
        for method, alerts in _method_alerts(
            clean, clean_res, budgets, partners, bounds, pooled
        ).items():
            false_alarm_totals[method] = false_alarm_totals.get(method, 0) + len(alerts)
        faulted = compute_metrics(inject_faults(rows, faults, seed))
        faulted_res = weekday_residuals(faulted)
        by_method = _method_alerts(faulted, faulted_res, budgets, partners, bounds, pooled)
        for fault in faults:
            injected[fault.kind] += 1
            for method, alerts in by_method.items():
                key = (fault.kind, method)
                detected[key] = detected.get(key, 0) + int(_detected(alerts, fault))
    methods = list(false_alarm_totals)
    fa = pd.DataFrame(
        {
            "method": methods,
            "per_week": [false_alarm_totals[m] / (len(seeds) * weeks) for m in methods],
        }
    )
    det = pd.DataFrame(
        [
            {
                "fault": kind,
                "method": method,
                "injected": injected[kind],
                "detected": detected.get((kind, method), 0),
                "rate": detected.get((kind, method), 0) / injected[kind],
            }
            for kind in FAULT_KINDS
            for method in methods
        ]
    )
    return BacktestResult(len(seeds), weeks, n_faults, fa, det)


def format_backtest(result: BacktestResult) -> str:
    """Plain-text tables: false alarms per week, then detection rate per fault type."""
    methods = result.methods()
    lines = [
        f"backtest: {result.seeds} seeds, replay {REPLAY_START.date()}..{REPLAY_END.date()} "
        f"({result.weeks:.2f} weeks), {result.faults_per_seed} injected faults per seed",
        "",
        "false alarms per week (clean replay, mean over seeds)",
    ]
    width = max(len(m) for m in methods)
    for row in result.false_alarms.itertuples(index=False):
        lines.append(f"  {row.method:<{width}}  {row.per_week:6.2f}")
    lines += ["", "detection rate over all seeds (faults with any alert on that partner and day)"]
    head = f"  {'fault':<16}" + "".join(f"{m:>{max(len(m), 8) + 2}}" for m in methods)
    lines.append(head)
    for kind in FAULT_KINDS:
        cells = []
        for m in methods:
            r = result.detection[
                (result.detection["fault"] == kind) & (result.detection["method"] == m)
            ]
            cells.append(f"{100 * float(r['rate'].iloc[0]):>{max(len(m), 8) + 1}.1f}%")
        lines.append(f"  {kind:<16}" + "".join(cells))
    return "\n".join(lines)
