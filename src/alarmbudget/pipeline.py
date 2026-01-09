"""Calibration and alerting: residuals, scales, budget, conformal thresholds and rules together."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from alarmbudget.budget import Allocation, allocate
from alarmbudget.config import REPLAY_END, REPLAY_START, TRAIN_END, TRAIN_START
from alarmbudget.conformal import Check, Threshold, calibrate_checks
from alarmbudget.residuals import standardise, training_scales, weekday_residuals
from alarmbudget.rules import RuleReference, build_references, rule_alerts

ALERT_COLUMNS = ("partner", "date", "kind", "check", "detail")
CALIBRATED_SCALE = "calibratable"


@dataclass
class Calibration:
    budget: float
    pooled: bool
    scales: pd.DataFrame
    allocations: dict[Check, Allocation]
    thresholds: dict[Check, Threshold]
    references: dict[str, RuleReference]
    pooled_n: dict[str, int] = field(default_factory=dict)

    def unusable(self) -> list[tuple[str, str, str]]:
        """(partner, metric, reason) for every check that cannot raise a conformal alert."""
        out = []
        for row in self.scales.itertuples(index=False):
            check = (row.partner, row.metric)
            if row.status != CALIBRATED_SCALE:
                out.append((row.partner, row.metric, row.reason))
            elif not self.thresholds[check].calibrated:
                t = self.thresholds[check]
                out.append((row.partner, row.metric, f"rank k={t.k} > n={t.n}"))
        return sorted(out)

    def to_json(self) -> str:
        doc = {
            "budget": self.budget,
            "pooled": self.pooled,
            "pooled_n": self.pooled_n,
            "scales": self.scales.astype(object)
            .where(self.scales.notna(), None)
            .to_dict(orient="records"),
            "allocations": [
                {"partner": c[0], "metric": c[1], "weekly": a.weekly, "alpha": a.alpha}
                for c, a in sorted(self.allocations.items())
            ],
            "thresholds": [
                {"partner": c[0], "metric": c[1], **t.__dict__}
                for c, t in sorted(self.thresholds.items())
            ],
            "references": {
                p: {"schema_signature": r.schema_signature, "modal_decimals": r.modal_decimals}
                for p, r in sorted(self.references.items())
            },
        }
        return json.dumps(doc, indent=1, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> Calibration:
        doc = json.loads(text)
        scales = pd.DataFrame(doc["scales"])
        return cls(
            budget=doc["budget"],
            pooled=doc["pooled"],
            pooled_n=doc["pooled_n"],
            scales=scales,
            allocations={
                (a["partner"], a["metric"]): Allocation(
                    (a["partner"], a["metric"]), a["weekly"], a["alpha"]
                )
                for a in doc["allocations"]
            },
            thresholds={
                (t["partner"], t["metric"]): Threshold(
                    t["status"], t["alpha"], t["n"], t["k"], t["value"]
                )
                for t in doc["thresholds"]
            },
            references={p: RuleReference(**r) for p, r in doc["references"].items()},
        )


def build_calibration(
    metrics: pd.DataFrame,
    budget: float,
    pooled: bool = True,
    weights: Mapping[Check, float] | None = None,
    residuals: pd.DataFrame | None = None,
) -> Calibration:
    """Fit scales on the training window, allocate the budget and set conformal thresholds."""
    if residuals is None:
        residuals = weekday_residuals(metrics)
    scales = training_scales(residuals)
    usable = scales[scales["status"] == CALIBRATED_SCALE]
    checks = sorted(zip(usable["partner"], usable["metric"], strict=True))
    allocations = allocate(budget, checks, weights)
    scores = _training_scores(residuals, usable)
    thresholds = calibrate_checks(scores, {c: a.alpha for c, a in allocations.items()}, pooled)
    pooled_n = {m: int(len(g)) for m, g in scores.groupby("metric", sort=True)}
    return Calibration(
        budget,
        pooled,
        scales,
        allocations,
        thresholds,
        build_references(metrics),
        pooled_n,
    )


def _training_scores(residuals: pd.DataFrame, usable: pd.DataFrame) -> pd.DataFrame:
    window = residuals[(residuals["date"] >= TRAIN_START) & (residuals["date"] <= TRAIN_END)]
    joined = window.merge(usable[["partner", "metric", "scale"]], on=["partner", "metric"])
    joined["abs_z"] = standardise(joined["residual"], joined["scale"]).abs()
    return joined.dropna(subset=["abs_z"])[["partner", "metric", "date", "abs_z"]]


def conformal_alerts(
    cal: Calibration, residuals: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """Alerts for partitions in [start, end] whose |z| exceeds a calibrated threshold."""
    window = residuals[(residuals["date"] >= start) & (residuals["date"] <= end)]
    window = window.merge(cal.scales[["partner", "metric", "scale"]], on=["partner", "metric"])
    window = window.assign(z=standardise(window["residual"], window["scale"]))
    limits = {c: t.value for c, t in cal.thresholds.items() if t.value is not None}
    limit = [limits.get(k, np.nan) for k in zip(window["partner"], window["metric"], strict=True)]
    hit = window[window["z"].abs().to_numpy() > np.asarray(limit, dtype=float)]
    detail = [
        f"z={z:+.1f} limit={limits[(p, m)]:.1f}"
        for p, m, z in zip(hit["partner"], hit["metric"], hit["z"], strict=True)
    ]
    out = pd.DataFrame(
        {
            "partner": hit["partner"].to_numpy(),
            "date": hit["date"].to_numpy(),
            "kind": "conformal",
            "check": hit["metric"].to_numpy(),
            "detail": detail,
        }
    )
    return out.reindex(columns=list(ALERT_COLUMNS))


def all_alerts(
    cal: Calibration,
    metrics: pd.DataFrame,
    start: pd.Timestamp = REPLAY_START,
    end: pd.Timestamp = REPLAY_END,
    residuals: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Conformal and rule alerts on [start, end], sorted by (partner, date, check, kind)."""
    if residuals is None:
        residuals = weekday_residuals(metrics)
    conformal = conformal_alerts(cal, residuals, start, end)
    rules = rule_alerts(metrics, cal.references, start, end)
    rules = pd.DataFrame(
        {
            "partner": rules["partner"],
            "date": rules["date"],
            "kind": "rule",
            "check": rules["name"],
            "detail": rules["detail"],
        }
    )
    frames = [f for f in (conformal, rules) if len(f)]
    if not frames:
        return pd.DataFrame(columns=list(ALERT_COLUMNS))
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["partner", "date", "check", "kind"]).reset_index(drop=True)
