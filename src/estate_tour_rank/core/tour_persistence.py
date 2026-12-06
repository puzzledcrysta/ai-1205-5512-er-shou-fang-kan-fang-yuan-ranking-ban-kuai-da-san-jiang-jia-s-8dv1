from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Callable, TypeVar

T = TypeVar("T")


class EstateRankException(Exception):
    """Root exception for estate tour ranking modules."""


class OptimisticRevisionCollision(EstateRankException):
    """Raised when strategy revision optimistic check fails."""


class ListingPayloadError(EstateRankException):
    """Raised when property listing payloads violate schema or finiteness rules."""


class JointDispatchConflict(EstateRankException):
    """Raised when concurrent joint-tour batches collide on an already occupied listing."""


def digest_structure(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def read_json_mapping(path: Path | str) -> dict[str, Any]:
    raw = Path(path).read_text(encoding="utf-8")
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ListingPayloadError(f"Expected JSON object in {path}")
    return obj


def persist_json_atomically(target_path: Path | str, payload: dict[str, Any]) -> Path:
    dest = Path(target_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".tour_snap_", suffix=".tmp", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, dest)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return dest


def open_tour_db(db_file: Path | str) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_file), timeout=15.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def run_immediate_tx(db_file: Path | str, fn: Callable[[sqlite3.Connection], T]) -> T:
    conn = open_tour_db(db_file)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        result = fn(conn)
        conn.execute("COMMIT;")
        return result
    except Exception:
        conn.execute("ROLLBACK;")
        raise
    finally:
        conn.close()


class TourSqliteBridge:
    """Thin schema bootstrap and WAL inspector around functional transaction helpers."""

    def __init__(self, db_file: Path | str) -> None:
        self.db_file = Path(db_file)
        self.db_file.parent.mkdir(parents=True, exist_ok=True)
        run_immediate_tx(self.db_file, self._create_schema)

    @staticmethod
    def _create_schema(conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tour_strategy_versions (
                strategy_id TEXT NOT NULL,
                revision_no INTEGER NOT NULL,
                config_hash TEXT NOT NULL,
                body_json TEXT NOT NULL,
                change_tag TEXT NOT NULL,
                is_current INTEGER NOT NULL DEFAULT 0,
                updated_ts INTEGER NOT NULL,
                PRIMARY KEY (strategy_id, revision_no)
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS estate_rank_traces (
                trace_id INTEGER PRIMARY KEY AUTOINCREMENT,
                trace_req_id TEXT NOT NULL,
                strategy_id TEXT NOT NULL,
                revision_no INTEGER NOT NULL,
                config_hash TEXT NOT NULL,
                eval_status TEXT NOT NULL,
                metrics_blob TEXT NOT NULL,
                slate_ids_blob TEXT NOT NULL,
                logged_ts INTEGER NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS joint_tour_batches (
                dispatch_id TEXT PRIMARY KEY,
                idempotency_key TEXT NOT NULL UNIQUE,
                request_canonical TEXT NOT NULL,
                result_json TEXT NOT NULL,
                created_ts INTEGER NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS joint_tour_occupancy (
                listing_id TEXT PRIMARY KEY,
                dispatch_id TEXT NOT NULL,
                buyer_id TEXT NOT NULL,
                occupied_ts INTEGER NOT NULL
            );
            """
        )

    def wal_status(self) -> str:
        conn = open_tour_db(self.db_file)
        try:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""
        finally:
            conn.close()
