from __future__ import annotations

from estate_tour_rank.agent_fatigue_guard.contracts import GuardedTourSlot
from estate_tour_rank.core.tour_persistence import TourSqliteBridge
from estate_tour_rank.estate_rank_trace.contracts import EstateTraceRecord, TourEvalReport
from estate_tour_rank.estate_rank_trace.tour_audit_metrics import TourAuditMetricsCalculator


class EstateRankTraceService:
    """Public service for evaluating estate tour rankings and persisting trace records."""

    def __init__(self, bridge: TourSqliteBridge | None = None) -> None:
        self._bridge = bridge
        self._calc = TourAuditMetricsCalculator()

    def evaluate_and_trace(
        self,
        trace_req_id: str,
        strategy_id: str,
        slate: list[GuardedTourSlot],
        vetoed_count: int,
        booked_ids: list[str] | set[str],
        revision_no: int,
        config_hash: str,
        top_k: int = 8,
        persist: bool = True,
        ts_override: int | None = None,
    ) -> tuple[TourEvalReport, int | None]:
        report = self._calc.evaluate(
            trace_req_id=trace_req_id,
            slate=slate,
            vetoed_count=vetoed_count,
            booked_ids=set(booked_ids),
            revision_no=revision_no,
            config_hash=config_hash,
            top_k=top_k,
        )
        trace_id: int | None = None
        if persist and self._bridge is not None:
            trace_id = self._calc.write_trace(
                bridge=self._bridge,
                strategy_id=strategy_id,
                report=report,
                ts_override=ts_override,
            )
        return report, trace_id

    def recent_traces(self, limit: int = 20) -> list[EstateTraceRecord]:
        if self._bridge is None:
            return []
        return self._calc.read_traces(self._bridge, limit=limit)
