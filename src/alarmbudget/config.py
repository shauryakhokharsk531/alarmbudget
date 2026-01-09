"""Fixed windows, metric names and constants shared by every module."""

from __future__ import annotations

import pandas as pd

HISTORY_START = pd.Timestamp("2025-11-01")
TRAIN_START = pd.Timestamp("2026-01-01")
TRAIN_END = pd.Timestamp("2026-03-31")
REPLAY_START = pd.Timestamp("2026-04-01")
REPLAY_END = pd.Timestamp("2026-05-30")

LOOKBACK_WEEKS = 8
MIN_LOOKBACK_WEEKS = 3
MIN_TRAIN_DAYS = 28
MAD_TO_SIGMA = 1.4826

SCHEMA_SIGNATURE = "hotel_id,room_type,rate,currency,availability,stay_date"

# Metrics that get a conformal check, in the order they are reported.
METRICS = (
    "row_count",
    "null_rate_room_type",
    "null_rate_rate",
    "distinct_hotels",
    "median_rate",
    "share_zero_availability",
)

# Counts and rates are modelled on the log scale, shares on the raw scale.
LOG_METRICS = frozenset({"row_count", "distinct_hotels", "median_rate"})

# Every column a partition summary carries besides partner and date.
SUMMARY_COLUMNS = (*METRICS, "checksum", "modal_decimals", "schema_signature")

FAULT_KINDS = (
    "currency_switch",
    "duplicated_file",
    "truncated_file",
    "null_flood",
    "precision_loss",
    "stale_resend",
)

DAYS_PER_WEEK = 7
