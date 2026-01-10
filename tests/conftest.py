from __future__ import annotations

import re

import pytest

from alarmbudget.generate import generate_rows
from alarmbudget.metrics import compute_metrics
from alarmbudget.pipeline import build_calibration
from alarmbudget.residuals import weekday_residuals

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def plain(text: str) -> str:
    """Strip ANSI codes and collapse whitespace before asserting on CLI output."""
    return re.sub(r"\s+", " ", ANSI.sub("", text)).strip()


@pytest.fixture(scope="session")
def rows():
    return generate_rows(9, rows_per_partition=40)


@pytest.fixture(scope="session")
def metrics(rows):
    return compute_metrics(rows)


@pytest.fixture(scope="session")
def residuals(metrics):
    return weekday_residuals(metrics)


@pytest.fixture(scope="session")
def pooled_cal(metrics, residuals):
    return build_calibration(metrics, 1.0, pooled=True, residuals=residuals)


@pytest.fixture(scope="session")
def unpooled_cal(metrics, residuals):
    return build_calibration(metrics, 1.0, pooled=False, residuals=residuals)
