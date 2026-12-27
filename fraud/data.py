"""PaySim as typed Parquet, and the time-based split.

The CSV is read once with DuckDB under a memory limit and written as zstd Parquet with explicit
types. Everything later reads the Parquet. Only TRANSFER and CASH_OUT are modelled: they are
the only types with fraud in PaySim.
"""
from dataclasses import dataclass
from pathlib import Path

import duckdb

SCORED_TYPES = ("TRANSFER", "CASH_OUT")

COLUMNS = {
    "step": "INTEGER",
    "type": "VARCHAR",
    "amount": "DOUBLE",
    "nameOrig": "VARCHAR",
    "oldbalanceOrg": "DOUBLE",
    "newbalanceOrig": "DOUBLE",
    "nameDest": "VARCHAR",
    "oldbalanceDest": "DOUBLE",
    "newbalanceDest": "DOUBLE",
    "isFraud": "TINYINT",
    "isFlaggedFraud": "TINYINT",
}


@dataclass(frozen=True)
class Split:
    """Inclusive step ranges. Train first, then validation, then test: never the reverse."""

    train: tuple[int, int] = (1, 400)
    val: tuple[int, int] = (401, 550)
    test: tuple[int, int] = (551, 743)


def connect(memory_limit: str = "1GB", threads: int = 4) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{memory_limit}'; SET threads = {threads}")
    return con


def prepare(csv: Path, parquet: Path, con: duckdb.DuckDBPyConnection | None = None) -> int:
    """Convert the PaySim CSV to Parquet; returns the row count."""
    con = con or connect()
    cols = ", ".join(f"'{k}': '{v}'" for k, v in COLUMNS.items())
    parquet.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"COPY (SELECT * FROM read_csv('{csv}', header = true, columns = {{{cols}}}) ORDER BY step)"
        f" TO '{parquet}' (FORMAT parquet, COMPRESSION zstd)"
    )
    return con.execute(f"SELECT count(*) FROM '{parquet}'").fetchone()[0]


def part(parquet: Path, which: str, split: Split = Split(), scored_only: bool = True) -> str:
    """SQL for one part of the split ("train", "val" or "test")."""
    lo, hi = getattr(split, which)
    where = f"step BETWEEN {lo} AND {hi}"
    if scored_only:
        where += f" AND type IN {SCORED_TYPES}"
    return f"SELECT * FROM '{parquet}' WHERE {where}"
