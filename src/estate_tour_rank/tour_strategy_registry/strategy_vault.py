from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from estate_tour_rank.core.tour_persistence import (
    ListingPayloadError,
    OptimisticRevisionCollision,
    TourSqliteBridge,
    digest_structure,
    open_tour_db,
    persist_json_atomically,
    run_immediate_tx,
)
from estate_tour_rank.tour_strategy_registry.contracts import (
    AgentFatigueConfig,
    CompoundDedupConfig,
    DistrictQuotaConfig,
    DropFreshnessConfig,
    StrategyRevisionEntry,
    TourStrategyBundle,
)


class TourStrategyVault:
    """SQLite WAL strategy vault using atomic immediate transactions and SHA-256 hashing."""

    def __init__(self, bridge: TourSqliteBridge, snapshot_path: Path | str) -> None:
        self.bridge = bridge
        self.snapshot_path = Path(snapshot_path)

    @staticmethod
    def sanitize_strategy(raw: dict[str, Any], strategy_id: str, revision_no: int) -> dict[str, Any]:
        weights = raw.get("model_weights")
        if not isinstance(weights, dict) or not weights:
            raise ListingPayloadError("model_weights must be a non-empty dict")
        tau = float(raw.get("calibration_tau", 1.2))
        if tau <= 0.0:
            raise ListingPayloadError("calibration_tau must be positive")
        ips_floor = float(raw.get("ips_min_propensity", 0.06))
        if not (0.0 < ips_floor <= 1.0):
            raise ListingPayloadError("ips_min_propensity must be inside (0, 1]")
        return {
            "strategy_id": strategy_id,
            "revision_no": revision_no,
            "model_weights": {str(k): float(v) for k, v in sorted(weights.items())},
            "ips_min_propensity": ips_floor,
            "calibration_tau": tau,
            "ood_energy_limit": max(0.1, float(raw.get("ood_energy_limit", 2.4))),
            "min_deal_prob_floor": min(0.95, max(0.01, float(raw.get("min_deal_prob_floor", 0.10)))),
            "drop_freshness": DropFreshnessConfig.from_obj(dict(raw.get("drop_freshness", {}))).to_dict(),
            "compound_dedup": CompoundDedupConfig.from_obj(dict(raw.get("compound_dedup", {}))).to_dict(),
            "district_quota": DistrictQuotaConfig.from_obj(dict(raw.get("district_quota", {}))).to_dict(),
            "agent_fatigue": AgentFatigueConfig.from_obj(dict(raw.get("agent_fatigue", {}))).to_dict(),
        }

    @staticmethod
    def bundle_from_dict(body: dict[str, Any], config_hash: str) -> TourStrategyBundle:
        return TourStrategyBundle(
            strategy_id=str(body["strategy_id"]),
            revision_no=int(body["revision_no"]),
            config_hash=config_hash,
            model_weights={str(k): float(v) for k, v in body["model_weights"].items()},
            ips_min_propensity=float(body["ips_min_propensity"]),
            calibration_tau=float(body["calibration_tau"]),
            ood_energy_limit=float(body["ood_energy_limit"]),
            min_deal_prob_floor=float(body["min_deal_prob_floor"]),
            drop_freshness=DropFreshnessConfig.from_obj(body["drop_freshness"]),
            compound_dedup=CompoundDedupConfig.from_obj(body["compound_dedup"]),
            district_quota=DistrictQuotaConfig.from_obj(body["district_quota"]),
            agent_fatigue=AgentFatigueConfig.from_obj(body["agent_fatigue"]),
        )

    def seed_if_missing(self, defaults: dict[str, Any], tag: str = "seed_init") -> TourStrategyBundle:
        sid = str(defaults.get("strategy_id", "urban_buyer_primary"))
        conn = open_tour_db(self.bridge.db_file)
        try:
            row = conn.execute(
                "SELECT body_json, config_hash FROM tour_strategy_versions WHERE strategy_id = ? AND is_current = 1",
                (sid,),
            ).fetchone()
            if row is not None:
                return self.bundle_from_dict(json.loads(row["body_json"]), str(row["config_hash"]))
        finally:
            conn.close()
        return self.publish_revision(sid, defaults, expected_revision=0, change_tag=tag)

    def publish_revision(
        self,
        strategy_id: str,
        updates: dict[str, Any],
        expected_revision: int,
        change_tag: str = "strategy_bump",
        ts_override: int | None = None,
    ) -> TourStrategyBundle:
        ts_val = int(time.time()) if ts_override is None else int(ts_override)

        def _tx(conn: sqlite3.Connection) -> tuple[dict[str, Any], str]:
            row = conn.execute(
                "SELECT revision_no, body_json FROM tour_strategy_versions WHERE strategy_id = ? ORDER BY revision_no DESC LIMIT 1",
                (strategy_id,),
            ).fetchone()
            cur_rev = int(row["revision_no"]) if row is not None else 0
            if cur_rev != expected_revision:
                raise OptimisticRevisionCollision(
                    f"Expected revision {expected_revision} for {strategy_id}, found {cur_rev}"
                )
            base_doc = json.loads(row["body_json"]) if row is not None else {}
            merged = dict(base_doc)
            merged.update(updates)
            next_rev = cur_rev + 1
            sanitized = self.sanitize_strategy(merged, strategy_id=strategy_id, revision_no=next_rev)
            cfg_hash = digest_structure(sanitized)
            conn.execute("UPDATE tour_strategy_versions SET is_current = 0 WHERE strategy_id = ?", (strategy_id,))
            conn.execute(
                """
                INSERT INTO tour_strategy_versions (
                    strategy_id, revision_no, config_hash, body_json, change_tag, is_current, updated_ts
                ) VALUES (?, ?, ?, ?, ?, 1, ?)
                """,
                (strategy_id, next_rev, cfg_hash, json.dumps(sanitized, sort_keys=True), change_tag, ts_val),
            )
            return sanitized, cfg_hash

        body, cfg_hash = run_immediate_tx(self.bridge.db_file, _tx)
        bundle = self.bundle_from_dict(body, cfg_hash)
        persist_json_atomically(self.snapshot_path, {"config_hash": cfg_hash, **bundle.as_payload()})
        return bundle

    def rollback_to_revision(
        self,
        strategy_id: str,
        target_revision: int,
        expected_current_revision: int,
    ) -> TourStrategyBundle:
        def _tx(conn: sqlite3.Connection) -> tuple[dict[str, Any], str]:
            cur_row = conn.execute(
                "SELECT revision_no FROM tour_strategy_versions WHERE strategy_id = ? AND is_current = 1",
                (strategy_id,),
            ).fetchone()
            cur_rev = int(cur_row["revision_no"]) if cur_row is not None else 0
            if cur_rev != expected_current_revision:
                raise OptimisticRevisionCollision(
                    f"Current revision mismatch: expected {expected_current_revision}, got {cur_rev}"
                )
            tgt = conn.execute(
                "SELECT body_json, config_hash FROM tour_strategy_versions WHERE strategy_id = ? AND revision_no = ?",
                (strategy_id, target_revision),
            ).fetchone()
            if tgt is None:
                raise ListingPayloadError(f"Strategy {strategy_id} rev {target_revision} does not exist")
            conn.execute("UPDATE tour_strategy_versions SET is_current = 0 WHERE strategy_id = ?", (strategy_id,))
            conn.execute(
                "UPDATE tour_strategy_versions SET is_current = 1 WHERE strategy_id = ? AND revision_no = ?",
                (strategy_id, target_revision),
            )
            return json.loads(tgt["body_json"]), str(tgt["config_hash"])

        body, cfg_hash = run_immediate_tx(self.bridge.db_file, _tx)
        bundle = self.bundle_from_dict(body, cfg_hash)
        persist_json_atomically(self.snapshot_path, {"config_hash": cfg_hash, **bundle.as_payload()})
        return bundle

    def load_active(self, strategy_id: str) -> TourStrategyBundle:
        conn = open_tour_db(self.bridge.db_file)
        try:
            row = conn.execute(
                "SELECT body_json, config_hash FROM tour_strategy_versions WHERE strategy_id = ? AND is_current = 1",
                (strategy_id,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            raise ListingPayloadError(f"Active strategy missing for {strategy_id}")
        return self.bundle_from_dict(json.loads(row["body_json"]), str(row["config_hash"]))

    def history(self, strategy_id: str) -> list[StrategyRevisionEntry]:
        conn = open_tour_db(self.bridge.db_file)
        try:
            rows = conn.execute(
                """
                SELECT strategy_id, revision_no, config_hash, change_tag, is_current, updated_ts
                FROM tour_strategy_versions
                WHERE strategy_id = ?
                ORDER BY revision_no ASC
                """,
                (strategy_id,),
            ).fetchall()
        finally:
            conn.close()
        return [
            StrategyRevisionEntry(
                strategy_id=str(r["strategy_id"]),
                revision_no=int(r["revision_no"]),
                config_hash=str(r["config_hash"]),
                change_tag=str(r["change_tag"]),
                is_current=bool(r["is_current"]),
                updated_ts=int(r["updated_ts"]),
            )
            for r in rows
        ]
