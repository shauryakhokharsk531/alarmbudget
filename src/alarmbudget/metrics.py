"""Per-partition metrics computed with DuckDB SQL.

The input is a table of file rows with one row per (partner, partition_date, row_no); the output
has one row per partition. Nothing here knows about thresholds.
"""

from __future__ import annotations

import duckdb
import pandas as pd

from alarmbudget.config import SCHEMA_SIGNATURE

ROW_COLUMNS = (
    "partner",
    "partition_date",
    "row_no",
    "hotel_id",
    "room_type",
    "rate",
    "currency",
    "availability",
    "stay_date",
    "schema_signature",
)

_SQL = """
WITH base AS (
    SELECT
        partner,
        CAST(partition_date AS DATE) AS day,
        row_no, hotel_id, room_type, rate, currency, availability, stay_date, schema_signature,
        CASE
            WHEN rate IS NULL THEN NULL
            WHEN abs(rate - round(rate, 0)) < 1e-6 THEN 0
            WHEN abs(rate * 10 - round(rate * 10, 0)) < 1e-6 THEN 1
            WHEN abs(rate * 100 - round(rate * 100, 0)) < 1e-6 THEN 2
            ELSE 3
        END AS decimals
    FROM rows_in
),
agg AS (
    SELECT
        partner,
        day,
        count(*) AS row_count,
        avg(CASE WHEN room_type IS NULL THEN 1.0 ELSE 0.0 END) AS null_rate_room_type,
        avg(CASE WHEN rate IS NULL THEN 1.0 ELSE 0.0 END) AS null_rate_rate,
        count(DISTINCT hotel_id) AS distinct_hotels,
        median(rate) AS median_rate,
        avg(CASE WHEN availability = 0 THEN 1.0 ELSE 0.0 END) AS share_zero_availability,
        md5(string_agg(
            concat_ws('|', hotel_id, coalesce(room_type, ''), coalesce(CAST(rate AS VARCHAR), ''),
                      currency, availability, stay_date),
            chr(10) ORDER BY row_no)) AS checksum,
        min(schema_signature) AS schema_signature
    FROM base
    GROUP BY partner, day
),
decimals_count AS (
    SELECT partner, day, decimals, count(*) AS n
    FROM base
    WHERE decimals IS NOT NULL
    GROUP BY partner, day, decimals
),
modal AS (
    SELECT partner, day, arg_max(decimals, n * 10 + decimals) AS modal_decimals
    FROM decimals_count
    GROUP BY partner, day
)
SELECT
    agg.partner AS partner,
    agg.day AS date,
    agg.row_count, agg.null_rate_room_type, agg.null_rate_rate, agg.distinct_hotels,
    agg.median_rate, agg.share_zero_availability, agg.checksum,
    modal.modal_decimals, agg.schema_signature
FROM agg
LEFT JOIN modal ON modal.partner = agg.partner AND modal.day = agg.day
ORDER BY agg.partner, agg.day
"""


def compute_metrics(rows: pd.DataFrame) -> pd.DataFrame:
    """Return one summary row per (partner, date), sorted by partner then date.

    Columns: partner, date, the six numeric metrics, checksum (md5 of the file content in row
    order), modal_decimals (most common count of decimal places in rate, ties to the larger
    count) and schema_signature.
    """
    if "schema_signature" not in rows.columns:
        rows = rows.assign(schema_signature=SCHEMA_SIGNATURE)
    con = duckdb.connect(":memory:")
    try:
        con.register("rows_in", rows)
        out = con.execute(_SQL).df()
    finally:
        con.close()
    out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")
    out["partner"] = out["partner"].astype(object)
    out["checksum"] = out["checksum"].astype(object)
    out["schema_signature"] = out["schema_signature"].astype(object)
    out["row_count"] = out["row_count"].astype("int64")
    out["distinct_hotels"] = out["distinct_hotels"].astype("int64")
    out["modal_decimals"] = out["modal_decimals"].astype("float64")
    return out.reset_index(drop=True)
