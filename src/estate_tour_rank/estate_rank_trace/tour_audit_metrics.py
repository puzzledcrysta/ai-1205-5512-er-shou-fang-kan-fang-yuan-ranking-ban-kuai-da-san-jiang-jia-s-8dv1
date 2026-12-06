from __future__ import annotations

import json
import math
import sqlite3
import time

from estate_tour_rank.agent_fatigue_guard.contracts import GuardedTourSlot
from estate_tour_rank.core.tour_persistence import TourSqliteBridge, open_tour_db, run_immediate_tx
from estate_tour_rank.estate_rank_trace.contracts import EstateTraceRecord, TourEvalReport


class TourAuditMetricsCalculator:
    """Zero-hit-safe estate tour metrics calculator and WAL trace repository."""

    @staticmethod
    def compound_diversity_ratio(slots: list[GuardedTourSlot]) -> float:
        if not slots:
            return 0.0
        unique_compounds = {s.dedup_slot.fresh_listing.valued.listing.compound_id for s in slots}
        return round(len(unique_compounds) / len(slots), 6)

    @staticmethod
    def compute_ranking_metrics(
        slate_ids: list[str],
        booked_ids: set[str],
        top_k: int,
    ) -> tuple[float, float, float, str, int]:
        if not slate_ids:
            return 0.0, 0.0, 0.0, "EMPTY_TOUR_SLATE", 1
        if not booked_ids:
            return 0.0, 0.0, 0.0, "ZERO_BOOKED_LABELS", 1

        k_ids = slate_ids[: max(1, top_k)]
        hits = 0
        dcg = 0.0
        first_hit = 0
        for idx, lid in enumerate(k_ids):
            if lid in booked_ids:
                hits += 1
                dcg += 1.0 / math.log2(idx + 2)
                if first_hit == 0:
                    first_hit = idx + 1

        ideal_n = min(len(booked_ids), len(k_ids))
        idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_n))
        if idcg <= 0.0:
            return 0.0, 0.0, 0.0, "ZERO_BOOKED_LABELS", 1

        hit_rate = round(hits / len(booked_ids), 6)
        ndcg = round(dcg / idcg, 6)
        mrr = round(1.0 / first_hit, 6) if first_hit > 0 else 0.0
        status = "OK" if hits > 0 else "ZERO_HITS_IN_SLATE"
        return hit_rate, ndcg, mrr, status, 0

    def evaluate(
        self,
        trace_req_id: str,
        slate: list[GuardedTourSlot],
        vetoed_count: int,
        booked_ids: set[str],
        revision_no: int,
        config_hash: str,
        top_k: int = 8,
    ) -> TourEvalReport:
        slate_ids = [s.dedup_slot.fresh_listing.valued.listing.listing_id for s in slate]
        ood_cnt = sum(1 for s in slate if s.dedup_slot.fresh_listing.valued.ood_flagged)
        hit_rate, ndcg, mrr, status, empty_lbl = self.compute_ranking_metrics(slate_ids, booked_ids, top_k=top_k)
        div_ratio = self.compound_diversity_ratio(slate)
        return TourEvalReport(
            trace_req_id=trace_req_id,
            eval_status=status,
            hit_rate_at_k=hit_rate,
            ndcg_at_k=ndcg,
            mrr=mrr,
            compound_diversity_ratio=div_ratio,
            slate_count=len(slate),
            vetoed_count=vetoed_count,
            ood_flagged_count=ood_cnt,
            empty_label_count=empty_lbl,
            revision_no=revision_no,
            config_hash=config_hash,
            slate_listing_ids=slate_ids,
        )

    @staticmethod
    def write_trace(
        bridge: TourSqliteBridge,
        strategy_id: str,
        report: TourEvalReport,
        ts_override: int | None = None,
    ) -> int:
        ts = int(time.time()) if ts_override is None else int(ts_override)
        blob = {
            "hit_rate_at_k": report.hit_rate_at_k,
            "ndcg_at_k": report.ndcg_at_k,
            "mrr": report.mrr,
            "compound_diversity_ratio": report.compound_diversity_ratio,
            "slate_count": report.slate_count,
            "vetoed_count": report.vetoed_count,
            "ood_flagged_count": report.ood_flagged_count,
            "empty_label_count": report.empty_label_count,
        }

        def _insert(conn: sqlite3.Connection) -> int:
            cur = conn.execute(
                """
                INSERT INTO estate_rank_traces (
                    trace_req_id, strategy_id, revision_no, config_hash,
                    eval_status, metrics_blob, slate_ids_blob, logged_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.trace_req_id,
                    strategy_id,
                    report.revision_no,
                    report.config_hash,
                    report.eval_status,
                    json.dumps(blob, sort_keys=True),
                    json.dumps(report.slate_listing_ids),
                    ts,
                ),
            )
            return int(cur.lastrowid or 0)

        return run_immediate_tx(bridge.db_file, _insert)

    @staticmethod
    def read_traces(bridge: TourSqliteBridge, limit: int = 20) -> list[EstateTraceRecord]:
        conn = open_tour_db(bridge.db_file)
        try:
            rows = conn.execute(
                """
                SELECT trace_id, trace_req_id, strategy_id, revision_no, config_hash,
                       eval_status, metrics_blob, slate_ids_blob, logged_ts
                FROM estate_rank_traces
                ORDER BY trace_id DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        finally:
            conn.close()
        return [
            EstateTraceRecord(
                trace_id=int(r["trace_id"]),
                trace_req_id=str(r["trace_req_id"]),
                strategy_id=str(r["strategy_id"]),
                revision_no=int(r["revision_no"]),
                config_hash=str(r["config_hash"]),
                eval_status=str(r["eval_status"]),
                metrics_blob=json.loads(r["metrics_blob"]),
                slate_ids_blob=json.loads(r["slate_ids_blob"]),
                logged_ts=int(r["logged_ts"]),
            )
            for r in rows
        ]
