from __future__ import annotations

from typing import Any

from estate_tour_rank.core.tour_persistence import TourSqliteBridge, digest_structure
from estate_tour_rank.joint_tour_dispatch.contracts import (
    JointBatchRequest,
    JointBatchResult,
)
from estate_tour_rank.joint_tour_dispatch.dispatch_engine import JointDispatchEngine
from estate_tour_rank.joint_tour_dispatch.dispatch_store import JointDispatchStore
from estate_tour_rank.listing_value_scorer.service import ListingValueScorerService
from estate_tour_rank.price_drop_freshness.service import PriceDropFreshnessService
from estate_tour_rank.tour_strategy_registry.service import TourStrategyRegistryService


class JointTourDispatchService:
    """Public facade: concurrent multi-buyer joint tour batch adjudication and dispatch.

    The service owns no in-memory occupancy state. All cross-batch exclusivity lives
    in the SQLite WAL occupancy ledger, so concurrent processes and batch reruns are
    resolved by the database rather than by caller-supplied batch boundaries.
    """

    def __init__(
        self,
        bridge: TourSqliteBridge,
        strategy_registry: TourStrategyRegistryService,
        value_scorer: ListingValueScorerService | None = None,
        freshness_service: PriceDropFreshnessService | None = None,
    ) -> None:
        self._bridge = bridge
        self._registry = strategy_registry
        self._store = JointDispatchStore(bridge)
        self._engine = JointDispatchEngine()
        self._value_scorer = value_scorer or ListingValueScorerService()
        self._freshness = freshness_service or PriceDropFreshnessService()

    @property
    def engine(self) -> JointDispatchEngine:
        return self._engine

    @property
    def store(self) -> JointDispatchStore:
        return self._store

    def _score_pool(
        self,
        raw_listings: list[dict[str, Any]],
        strategy_id: str,
        now_ts: int,
    ) -> list:
        bundle = self._registry.current_strategy(strategy_id)
        candidates = self._value_scorer.parse_listings(raw_listings)
        valued = self._value_scorer.score_listings(candidates, strategy=bundle)
        return self._freshness.apply_freshness_decay(valued, now_ts=now_ts, strategy=bundle)

    def adjudicate_only(
        self,
        batch_doc: dict[str, Any],
        raw_listings: list[dict[str, Any]],
        strategy_id: str = "urban_buyer_primary",
        pre_occupied: set[str] | None = None,
    ) -> JointBatchResult:
        """Deterministic, persistence-free adjudication used by tests and replanning."""
        request = JointBatchRequest.from_raw(batch_doc)
        bundle = self._registry.current_strategy(strategy_id)
        fresh = self._score_pool(raw_listings, strategy_id, request.now_ts)
        occupied = set(pre_occupied or ())
        itineraries, rejections, all_occupied = self._engine.adjudicate(request, fresh, occupied)
        canonical = request.canonical_payload()
        dispatch_id = self._store.derive_dispatch_id(canonical)
        status = self._engine.resolve_batch_status(len(request.buyers), len(itineraries))
        newly_locked = tuple(sorted(all_occupied - set(pre_occupied or ())))
        return JointBatchResult(
            dispatch_id=dispatch_id,
            batch_ref=request.batch_ref,
            batch_status=status,
            strategy_id=bundle.strategy_id,
            revision_no=bundle.revision_no,
            config_hash=bundle.config_hash,
            dispatched=itineraries,
            rejections=rejections,
            occupied_listing_ids=newly_locked,
            total_buyers=len(request.buyers),
            dispatched_buyer_count=len(itineraries),
            replayed=False,
        )

    def submit_batch(
        self,
        batch_doc: dict[str, Any],
        raw_listings: list[dict[str, Any]],
        strategy_id: str = "urban_buyer_primary",
        idempotency_key: str | None = None,
    ) -> JointBatchResult:
        """Adjudicate one batch and atomically commit its listing occupancy.

        Rerunning the same batch returns the stored dispatch (``replayed=True``) and
        never inserts additional occupancy rows.
        """
        request = JointBatchRequest.from_raw(batch_doc)
        canonical = request.canonical_payload()
        canonical_blob = digest_structure(canonical)
        idem_key = idempotency_key or f"{request.batch_ref}:{canonical_blob[:24]}"

        replay = self._store.lookup_by_idempotency_key(idem_key)
        if replay is not None:
            return self._payload_to_result(replay, replayed=True)

        pre_occupied = self._store.load_occupied_listings()
        result = self.adjudicate_only(
            batch_doc,
            raw_listings,
            strategy_id=strategy_id,
            pre_occupied=pre_occupied,
        )
        payload = result.to_payload()
        occupancy_rows: list[tuple[str, str, str]] = []
        for itinerary in result.dispatched:
            for lid in itinerary.listing_ids:
                occupancy_rows.append((lid, result.dispatch_id, itinerary.buyer_id))
        stored = self._store.commit_batch(
            dispatch_id=result.dispatch_id,
            idempotency_key=idem_key,
            canonical_request=canonical,
            result_payload=payload,
            occupancy_rows=occupancy_rows,
        )
        return self._payload_to_result(stored, replayed=bool(stored.get("replayed")))

    def get_dispatched_batch(self, dispatch_id: str) -> dict[str, Any] | None:
        return self._store.get_batch(dispatch_id)

    def list_dispatched_batches(self, limit: int = 20) -> list[dict[str, Any]]:
        return self._store.list_batches(limit=limit)

    def occupied_listings(self) -> set[str]:
        return self._store.load_occupied_listings()

    @staticmethod
    def _payload_to_result(payload: dict[str, Any], replayed: bool) -> JointBatchResult:
        from estate_tour_rank.joint_tour_dispatch.contracts import (
            BuyerRejection,
            DispatchedItinerary,
        )

        itineraries = [
            DispatchedItinerary(
                buyer_id=doc["buyer_id"],
                status=doc["status"],
                slot_count=doc["slot_count"],
                listing_ids=tuple(doc["listing_ids"]),
                compounds=tuple(doc["compounds"]),
                submarkets=tuple(doc["submarkets"]),
                agents=tuple(doc["agents"]),
                agent_counts=dict(doc["agent_counts"]),
                submarket_counts=dict(doc["submarket_counts"]),
                tour_scores=tuple(doc["tour_scores"]),
            )
            for doc in payload["dispatched_itineraries"]
        ]
        rejections = [
            BuyerRejection(
                buyer_id=doc["buyer_id"],
                reason_code=doc["reason_code"],
                detail=doc["detail"],
                offender_listing_ids=tuple(doc["offender_listing_ids"]),
            )
            for doc in payload["rejections"]
        ]
        return JointBatchResult(
            dispatch_id=payload["dispatch_id"],
            batch_ref=payload["batch_ref"],
            batch_status=payload["batch_status"],
            strategy_id=payload["strategy_id"],
            revision_no=payload["revision_no"],
            config_hash=payload["config_hash"],
            dispatched=itineraries,
            rejections=rejections,
            occupied_listing_ids=tuple(payload["occupied_listing_ids"]),
            total_buyers=int(payload["total_buyers"]),
            dispatched_buyer_count=int(payload["dispatched_buyer_count"]),
            replayed=replayed,
        )
