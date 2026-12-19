"""Small helpers to run DuckDB SQL files.

The SQL files in sql/ contain placeholders like {sales_file}. We fill them with file paths that
come from config.py (never from user input), so plain text substitution is safe here.
"""

from pathlib import Path

import duckdb

from utils import config


def connect() -> duckdb.DuckDBPyConnection:
    """Open an in-memory DuckDB connection with laptop-friendly settings."""
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{config.DUCKDB_MEMORY_LIMIT}'")
    # Don't keep rows in file order: lets DuckDB stream big queries with much less memory.
    con.execute("SET preserve_insertion_order = false")
    # Where DuckDB may spill to disk if a query needs more than memory_limit.
    tmp = config.PROCESSED_DIR / "duckdb_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory = '{_sql_path(tmp)}'")
    return con


def _sql_path(path: Path) -> str:
    """Path as a string DuckDB accepts inside single quotes (forward slashes, quotes escaped)."""
    return str(path).replace("\\", "/").replace("'", "''")


def default_params() -> dict[str, str]:
    """File paths every SQL file may use."""
    return {
        "sales_file": _sql_path(config.SALES_FILE),
        "calendar_file": _sql_path(config.CALENDAR_FILE),
        "prices_file": _sql_path(config.PRICES_FILE),
        "sales_long": _sql_path(config.SALES_LONG_FILE),
        "processed": _sql_path(config.PROCESSED_DIR),
    }


def run_sql_file(con: duckdb.DuckDBPyConnection, filename: str, **extra: str) -> None:
    """Run every statement in sql/<filename> after filling in the {placeholders}."""
    text = (config.SQL_DIR / filename).read_text(encoding="utf-8")
    params = default_params() | {k: str(v) for k, v in extra.items()}
    con.execute(text.format(**params))
