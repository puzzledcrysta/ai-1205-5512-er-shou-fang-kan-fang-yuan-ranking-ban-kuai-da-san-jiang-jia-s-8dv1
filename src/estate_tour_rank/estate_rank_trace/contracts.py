from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TourEvalReport:
    trace_req_id: str
    eval_status: str
    hit_rate_at_k: float
    ndcg_at_k: float
    mrr: float
    compound_diversity_ratio: float
    slate_count: int
    vetoed_count: int
    ood_flagged_count: int
    empty_label_count: int
    revision_no: int
    config_hash: str
    slate_listing_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class EstateTraceRecord:
    trace_id: int
    trace_req_id: str
    strategy_id: str
    revision_no: int
    config_hash: str
    eval_status: str
    metrics_blob: dict[str, object]
    slate_ids_blob: list[str]
    logged_ts: int
