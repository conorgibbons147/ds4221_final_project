"""
db.py -- tiny helpers for opening the DuckDB database.

DuckDB is an "embedded" database: there is no server to start. The whole
database is one file (data/rag.duckdb) and duckdb.connect() opens it.
"""

import duckdb

from rag import config


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open the project database, creating the folder and tables if needed.

    read_only=True lets several scripts (e.g. the demo and an evaluation)
    read the database at the same time. Only one process may WRITE at once.
    """
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)

    if read_only:
        if not config.DB_PATH.exists():
            raise FileNotFoundError(
                f"{config.DB_PATH} does not exist yet -- run `python -m rag.ingest` first."
            )
        return duckdb.connect(str(config.DB_PATH), read_only=True)

    con = duckdb.connect(str(config.DB_PATH))
    # Run schema.sql. Every statement uses IF NOT EXISTS, so this is safe
    # to do every time we open the database for writing.
    con.execute(config.SCHEMA_PATH.read_text())
    return con
