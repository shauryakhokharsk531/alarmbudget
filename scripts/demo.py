"""End-to-end demo: generate, calibrate (pooled and unpooled), check one date, backtest.

Writes the feeds to ./data, which is git-ignored.
"""

from __future__ import annotations

from alarmbudget.cli import main


def run(*args: str) -> None:
    print("$ alarmbudget " + " ".join(args))
    main(list(args))
    print()


if __name__ == "__main__":
    run("generate", "--seed", "9")
    run("calibrate", "--budget", "1.0", "--unpooled")
    run("calibrate", "--budget", "1.0")
    run("check", "--date", "2026-05-02", "--faulted")
    run("backtest", "--seeds", "10")
