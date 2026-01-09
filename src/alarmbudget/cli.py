"""Command line: generate, calibrate, check, backtest."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from alarmbudget.backtest import DEFAULT_BUDGETS, format_backtest, run_backtest
from alarmbudget.config import REPLAY_END, TRAIN_START
from alarmbudget.faults import inject_faults, schedule_faults
from alarmbudget.generate import PARTNERS, generate_rows
from alarmbudget.metrics import compute_metrics
from alarmbudget.pipeline import Calibration, all_alerts, build_calibration
from alarmbudget.report import format_alerts, format_calibration
from alarmbudget.residuals import weekday_residuals
from alarmbudget.storage import CALIBRATION_FILE, read_meta, read_rows, write_rows


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="alarmbudget", description="Conformal feed checks sized by a false-alarm budget."
    )
    parser.add_argument("--data", type=Path, default=Path("data"), help="working directory")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="write the synthetic partner feeds")
    gen.add_argument("--seed", type=int, default=9)
    gen.add_argument("--rows", type=int, default=100, help="rows per weekday partition")

    cal = sub.add_parser("calibrate", help="allocate the budget and set thresholds")
    cal.add_argument("--budget", type=float, default=1.0, help="expected false alarms per week")
    cal.add_argument("--unpooled", action="store_true", help="calibrate each partner on its own")

    chk = sub.add_parser("check", help="run the checks for one date")
    chk.add_argument("--date", required=True)
    chk.add_argument(
        "--faulted", action="store_true", help="replay the seeded fault schedule of `generate`"
    )

    bt = sub.add_parser("backtest", help="replay the window and compare with baselines")
    bt.add_argument("--seeds", type=int, default=10)
    bt.add_argument("--budget", type=float, nargs="+", default=list(DEFAULT_BUDGETS))
    bt.add_argument("--rows", type=int, default=100)
    return parser


def _load_metrics(directory: Path, faulted: bool = False) -> pd.DataFrame:
    rows = read_rows(directory)
    if faulted:
        seed = int(read_meta(directory)["seed"])
        currencies = {p.name: p.currency for p in PARTNERS}
        calibrated = [p.name for p in PARTNERS if p.start <= TRAIN_START]
        rows = inject_faults(rows, schedule_faults(seed, calibrated, currencies), seed)
    return compute_metrics(rows)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    directory: Path = args.data
    if args.command == "generate":
        rows = generate_rows(args.seed, args.rows)
        path = write_rows(rows, directory, args.seed, args.rows)
        print(f"wrote {len(rows)} rows for {rows['partner'].nunique()} partners to {path}")
        print(f"seed {args.seed}, {rows['partition_date'].nunique()} days to {REPLAY_END.date()}")
    elif args.command == "calibrate":
        metrics = _load_metrics(directory)
        cal = build_calibration(metrics, args.budget, pooled=not args.unpooled)
        (directory / CALIBRATION_FILE).write_text(cal.to_json() + "\n")
        print(format_calibration(cal))
    elif args.command == "check":
        date = pd.Timestamp(args.date)
        path = directory / CALIBRATION_FILE
        if not path.exists():
            print(f"{path} not found; run `alarmbudget calibrate` first", file=sys.stderr)
            return 2
        cal = Calibration.from_json(path.read_text())
        metrics = _load_metrics(directory, args.faulted)
        alerts = all_alerts(cal, metrics, date, date, weekday_residuals(metrics))
        print(format_alerts(alerts, date))
    elif args.command == "backtest":
        result = run_backtest(range(args.seeds), args.budget, args.rows)
        print(format_backtest(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
