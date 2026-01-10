"""Reading and writing the generated feeds (Parquet through DuckDB) and the calibration file."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

ROWS_FILE = "rows.parquet"
META_FILE = "meta.json"
CALIBRATION_FILE = "calibration.json"


def write_rows(rows: pd.DataFrame, directory: Path, seed: int, rows_per_partition: int) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ROWS_FILE
    con = duckdb.connect(":memory:")
    try:
        con.register("rows_out", rows)
        con.execute(f"COPY (SELECT * FROM rows_out) TO '{path.as_posix()}' (FORMAT parquet)")
    finally:
        con.close()
    meta = {"seed": seed, "rows_per_partition": rows_per_partition}
    (directory / META_FILE).write_text(json.dumps(meta, sort_keys=True) + "\n")
    return path


def read_rows(directory: Path) -> pd.DataFrame:
    path = directory / ROWS_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `alarmbudget generate` first")
    con = duckdb.connect(":memory:")
    try:
        rows = con.execute(f"SELECT * FROM read_parquet('{path.as_posix()}')").df()
    finally:
        con.close()
    rows["partition_date"] = pd.to_datetime(rows["partition_date"]).astype("datetime64[ns]")
    return rows


def read_meta(directory: Path) -> dict:
    return json.loads((directory / META_FILE).read_text())
