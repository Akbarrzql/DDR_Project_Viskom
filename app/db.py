"""Lokasi data aplikasi dan koneksi SQLite bersama untuk web dan worker."""
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("FUNDUS_DATA_DIR", PROJECT_DIR / "data" / "processed" / "web-demo")).resolve()
DB_PATH = DATA_DIR / "cases.sqlite3"


@contextmanager
def connect(write: bool = False):
    """Satu koneksi per pemakaian. `write=True` membungkusnya dalam transaksi yang di-commit."""
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 10000")
    try:
        if write:
            with connection:
                yield connection
        else:
            yield connection
    finally:
        connection.close()


def init() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with connect() as connection:
        # WAL: proses web dan thread worker bisa membaca saat yang lain menulis.
        connection.execute("PRAGMA journal_mode = WAL")


def has_column(connection, table: str, column: str) -> bool:
    return any(row["name"] == column for row in connection.execute(f"PRAGMA table_info({table})"))
