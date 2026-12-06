from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from estate_tour_rank.agent_fatigue_guard.service import AgentFatigueGuardService
from estate_tour_rank.compound_dedup_win.service import CompoundDedupWinService
from estate_tour_rank.core.tour_persistence import TourSqliteBridge, read_json_mapping
from estate_tour_rank.district_mix_quota.service import DistrictMixQuotaService
from estate_tour_rank.estate_rank_trace.service import EstateRankTraceService
from estate_tour_rank.joint_tour_dispatch.service import JointTourDispatchService
from estate_tour_rank.listing_value_scorer.service import ListingValueScorerService
from estate_tour_rank.price_drop_freshness.service import PriceDropFreshnessService
from estate_tour_rank.tour_strategy_registry.service import TourStrategyRegistryService


def resolve_strategy_file() -> Path:
    env_val = os.environ.get("ESTATE_TOUR_STRATEGY")
    if env_val:
        return Path(env_val)
    return Path(__file__).resolve().parents[2] / "configs" / "tour_rank_defaults.json"


def resolve_sample_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "sample_data"


class EstateTourOrchestrator:
    """End-to-end orchestrator across all 7 estate tour ranking modules."""

    def __init__(
        self,
        db_file: Path | str,
        snapshot_file: Path | str,
        strategy_file: Path | str | None = None,
    ) -> None:
        self.bridge = TourSqliteBridge(db_file)
        self.strategy_registry = TourStrategyRegistryService(self.bridge, snapshot_file)
        self.value_scorer = ListingValueScorerService()
        self.drop_freshness = PriceDropFreshnessService()
        self.compound_dedup = CompoundDedupWinService()
        self.district_quota = DistrictMixQuotaService()
        self.fatigue_guard = AgentFatigueGuardService()
        self.trace_service = EstateRankTraceService(self.bridge)
        self.joint_dispatch = JointTourDispatchService(
            bridge=self.bridge,
            strategy_registry=self.strategy_registry,
            value_scorer=self.value_scorer,
            freshness_service=self.drop_freshness,
        )

        self.strategy_registry.subscribe_invalidation(self.compound_dedup.on_strategy_invalidated)
        self.strategy_registry.subscribe_invalidation(self.district_quota.on_strategy_invalidated)
        self.strategy_registry.subscribe_invalidation(self.fatigue_guard.on_strategy_invalidated)

        cfg = Path(strategy_file) if strategy_file is not None else resolve_strategy_file()
        self.strategy_registry.bootstrap_file(cfg)

    def sort_listings_pool(
        self,
        pool_doc: dict[str, Any],
        strategy_id: str = "urban_buyer_primary",
        persist_trace: bool = True,
    ) -> dict[str, Any]:
        bundle = self.strategy_registry.current_strategy(strategy_id)
        trace_req_id = str(pool_doc.get("trace_req_id", "tour-req-adhoc"))
        now_ts = int(pool_doc.get("now_ts", 0))
        slate_size = int(pool_doc.get("slate_size", bundle.district_quota.slate_size))
        booked_ids = [str(x) for x in pool_doc.get("booked_listing_ids", [])]

        candidates = self.value_scorer.parse_listings(list(pool_doc.get("listings", [])))
        valued = self.value_scorer.score_listings(candidates, strategy=bundle)
        fresh = self.drop_freshness.apply_freshness_decay(valued, now_ts=now_ts, strategy=bundle)
        deduped = self.compound_dedup.deduplicate_listings(fresh, strategy=bundle, limit=slate_size)
        mixed = self.district_quota.enforce_district_mix(
            deduped.admitted_slots,
            strategy=bundle,
            target_slate=slate_size,
        )
        guarded = self.fatigue_guard.apply_fatigue_guard(mixed.mixed_slots, strategy=bundle)

        eval_report, trace_id = self.trace_service.evaluate_and_trace(
            trace_req_id=trace_req_id,
            strategy_id=bundle.strategy_id,
            slate=guarded.final_slate,
            vetoed_count=len(deduped.vetoed_listings),
            booked_ids=booked_ids,
            revision_no=bundle.revision_no,
            config_hash=bundle.config_hash,
            top_k=slate_size,
            persist=persist_trace,
        )

        ranked_slate = [
            {
                "rank": slot.final_rank,
                "listing_id": slot.dedup_slot.fresh_listing.valued.listing.listing_id,
                "compound_id": slot.dedup_slot.fresh_listing.valued.listing.compound_id,
                "submarket": slot.dedup_slot.fresh_listing.valued.listing.submarket,
                "agent_id": slot.dedup_slot.fresh_listing.valued.listing.agent_id,
                "ips_multiplier": slot.dedup_slot.fresh_listing.valued.ips_multiplier,
                "deal_probability": slot.dedup_slot.fresh_listing.valued.deal_probability,
                "ood_flagged": slot.dedup_slot.fresh_listing.valued.ood_flagged,
                "active_price_drop": slot.dedup_slot.fresh_listing.active_price_drop,
                "drop_status": slot.dedup_slot.fresh_listing.drop_status,
                "fatigue_penalized": slot.fatigue_penalized,
                "final_tour_score": slot.final_tour_score,
                "dominant_constraint": (
                    slot.dedup_slot.conflict_note.dominant_constraint
                    if slot.dedup_slot.conflict_note
                    else None
                ),
            }
            for slot in guarded.final_slate
        ]
        vetoed = [
            {
                "listing_id": item.valued.listing.listing_id,
                "reason": "unverified_listing",
            }
            for item in deduped.vetoed_listings
        ]
        return {
            "trace_req_id": trace_req_id,
            "strategy_id": bundle.strategy_id,
            "revision_no": bundle.revision_no,
            "config_hash": bundle.config_hash,
            "trace_id": trace_id,
            "ranked_slate": ranked_slate,
            "vetoed_listings": vetoed,
            "submarket_counts": mixed.submarket_counts,
            "quota_strictly_conserved": mixed.cap_plan.strictly_conserved,
            "submarket_allocations": {k: v.allocated_units for k, v in mixed.cap_plan.allocations.items()},
            "agent_counts": guarded.agent_counts,
            "eval_report": asdict(eval_report),
            "cache_resets": {
                "compound_dedup": self.compound_dedup.cache_resets,
                "district_quota": self.district_quota.cache_resets,
                "fatigue_guard": self.fatigue_guard.cache_resets,
            },
        }

    def run_sample_pool(self, filename: str) -> dict[str, Any]:
        doc = read_json_mapping(resolve_sample_dir() / filename)
        return self.sort_listings_pool(doc)

    def submit_joint_batch(
        self,
        batch_doc: dict[str, Any],
        listings: list[dict[str, Any]] | None = None,
        strategy_id: str = "urban_buyer_primary",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        raw_listings = list(listings if listings is not None else batch_doc.get("listings", []))
        result = self.joint_dispatch.submit_batch(
            batch_doc=batch_doc,
            raw_listings=raw_listings,
            strategy_id=strategy_id,
            idempotency_key=idempotency_key,
        )
        return result.to_payload()

    def preview_joint_batch(
        self,
        batch_doc: dict[str, Any],
        listings: list[dict[str, Any]] | None = None,
        strategy_id: str = "urban_buyer_primary",
    ) -> dict[str, Any]:
        raw_listings = list(listings if listings is not None else batch_doc.get("listings", []))
        result = self.joint_dispatch.adjudicate_only(batch_doc, raw_listings, strategy_id=strategy_id)
        return result.to_payload()


__all__ = [
    "EstateTourOrchestrator",
    "resolve_sample_dir",
    "resolve_strategy_file",
]
