"""SQLite 接続のラッパー。

MVP は SQLite（03-architecture.md 10-1）。音声は保存しないため、
この層を流れるのはテキストとメタデータのみである。
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any

_SCHEMA_PATH = Path(__file__).parent / "schema.sql"

# 旧 DB への冪等な列追加 (10-adult-expansion 22-2)。
# schema.sql は CREATE TABLE IF NOT EXISTS のみなので、既存テーブルには新しい列が
# 自動では増えない。PRAGMA table_info で無さを確認してから ALTER する。
_ADDED_COLUMNS: tuple[tuple[str, str, str, str], ...] = (
    # (テーブル, 列名, 定義, 追加 SQL)
    (
        "children",
        "user_type",
        "TEXT NOT NULL DEFAULT 'child'",
        "ALTER TABLE children ADD COLUMN user_type TEXT NOT NULL DEFAULT 'child'",
    ),
)


def _migrate_added_columns(conn: sqlite3.Connection) -> None:
    for table, column, _definition, ddl in _ADDED_COLUMNS:
        existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
        if not existing:
            continue  # テーブルが存在しない DB (移行前に.schema.sql を流し込む想定) では何もしない
        if column not in existing:
            conn.execute(ddl)


class Database:
    """1 つの SQLite ファイル（またはメモリ内 DB）へのスレッドセーフな接続。"""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")

    @classmethod
    def in_memory(cls) -> Database:
        return cls(":memory:")

    def init_schema(self) -> None:
        """schema.sql を流し込み、旧 DB には増えた列を足す（冪等）(10-adult-expansion 22-2)。"""
        script = _SCHEMA_PATH.read_text(encoding="utf-8")
        with self._lock, self._conn:
            self._conn.executescript(script)
            _migrate_added_columns(self._conn)

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Cursor:
        with self._lock, self._conn:
            return self._conn.execute(sql, params)

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def query_one(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Row | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def close(self) -> None:
        with self._lock:
            self._conn.close()
