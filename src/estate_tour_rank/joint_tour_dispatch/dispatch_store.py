from __future__ import annotations

import json
import sqlite3
import time
from typing import Any

from estate_tour_rank.core.tour_persistence import (
    JointDispatchConflict,
    TourSqliteBridge,
    digest_structure,
    open_tour_db,
    run_immediate_tx,
)


class JointDispatchStore:
    """SQLite WAL ledger for finalized joint batches and global listing occupancy."""

    def __init__(self, bridge: TourSqliteBridge) -> None:
        self.bridge = bridge

    @staticmethod
    def derive_dispatch_id(canonical_request: dict[str, Any]) -> str:
        return "jtd_" + digest_structure(canonical_request)[:16]

    def load_occupied_listings(self) -> set[str]:
        conn = open_tour_db(self.bridge.db_file)
        try:
            rows = conn.execute("SELECT listing_id FROM joint_tour_occupancy").fetchall()
        finally:
            conn.close()
        return {str(row[0]) for row in rows}

    def lookup_by_idempotency_key(self, idempotency_key: str) -> dict[str, Any] | None:
        conn = open_tour_db(self.bridge.db_file)
        try:
            row = conn.execute(
                "SELECT result_json FROM joint_tour_batches WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        return json.loads(str(row["result_json"]))

    def commit_batch(
        self,
        dispatch_id: str,
        idempotency_key: str,
        canonical_request: dict[str, Any],
        result_payload: dict[str, Any],
        occupancy_rows: list[tuple[str, str, str]],
        ts_override: int | None = None,
    ) -> dict[str, Any]:
        ts_val = int(time.time()) if ts_override is None else int(ts_override)
        canonical_blob = json.dumps(canonical_request, sort_keys=True, ensure_ascii=False)
        result_blob = json.dumps(result_payload, sort_keys=True, ensure_ascii=False)

        def _tx(conn: sqlite3.Connection) -> dict[str, Any]:
            existing = conn.execute(
                "SELECT result_json FROM joint_tour_batches WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                replay = json.loads(str(existing["result_json"]))
                replay["replayed"] = True
                return replay
            if occupancy_rows:
                placeholders = ",".join("?" for _ in occupancy_rows)
                colliding = conn.execute(
                    f"SELECT listing_id FROM joint_tour_occupancy WHERE listing_id IN ({placeholders})",
                    tuple(row[0] for row in occupancy_rows),
                ).fetchall()
                if colliding:
                    ids = ", ".join(str(row[0]) for row in colliding)
                    raise JointDispatchConflict(f"listings already occupied by a confirmed batch: {ids}")
            conn.execute(
                """
                INSERT INTO joint_tour_batches (
                    dispatch_id, idempotency_key, request_canonical, result_json, created_ts
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (dispatch_id, idempotency_key, canonical_blob, result_blob, ts_val),
            )
            try:
                conn.executemany(
                    """
                    INSERT INTO joint_tour_occupancy (listing_id, dispatch_id, buyer_id, occupied_ts)
                    VALUES (?, ?, ?, ?)
                    """,
                    [(lid, dispatch_id, buyer_id, ts_val) for lid, _, buyer_id in occupancy_rows],
                )
            except sqlite3.IntegrityError as exc:
                raise JointDispatchConflict(f"occupancy unique constraint rejected batch {dispatch_id}: {exc}") from exc
            stored = dict(result_payload)
            stored["replayed"] = False
            return stored

        return run_immediate_tx(self.bridge.db_file, _tx)

    def get_batch(self, dispatch_id: str) -> dict[str, Any] | None:
        conn = open_tour_db(self.bridge.db_file)
        try:
            row = conn.execute(
                "SELECT result_json FROM joint_tour_batches WHERE dispatch_id = ?",
                (dispatch_id,),
            ).fetchone()
        finally:
            conn.close()
        return json.loads(str(row["result_json"])) if row is not None else None

    def list_batches(self, limit: int = 20) -> list[dict[str, Any]]:
        conn = open_tour_db(self.bridge.db_file)
        try:
            rows = conn.execute(
                "SELECT result_json FROM joint_tour_batches ORDER BY created_ts DESC, dispatch_id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        finally:
            conn.close()
        return [json.loads(str(row["result_json"])) for row in rows]
