from __future__ import annotations

import unittest

from estate_tour_rank.compound_dedup_win import CompoundDedupWinService
from estate_tour_rank.district_mix_quota import DistrictMixQuotaService
from estate_tour_rank.listing_value_scorer import ListingCandidate, ListingValueScorerService
from estate_tour_rank.price_drop_freshness import PriceDropFreshnessService
from estate_tour_rank.tour_strategy_registry.contracts import (
    AgentFatigueConfig,
    CompoundDedupConfig,
    DistrictQuotaConfig,
    DropFreshnessConfig,
    TourStrategyBundle,
)


def _dedup_slots(submarkets: list[str], now_ts: int = 1733400000):
    scorer = ListingValueScorerService()
    fresh = PriceDropFreshnessService()
    dedup = CompoundDedupWinService()
    cands = [
        ListingCandidate.from_raw(
            {
                "listing_id": f"apt_{i}",
                "compound_id": f"cmp_{i}",
                "submarket": sub,
                "agent_id": f"ag_{i}",
                "floor_band": "mid",
                "verified": True,
                "drop_ts": 0,
                "drop_expiry_ts": 0,
                "price_drop_pct": 0.0,
                "click_pos": 1,
                "historical_tour_ctr": 0.30 - i * 0.01,
                "school_district_score": 0.85,
                "price_per_sqm_edge": 0.80,
                "layout_fit": 0.82,
                "transit_access": 0.84,
                "commute_km": 3.0,
            }
        )
        for i, sub in enumerate(submarkets)
    ]
    return dedup.deduplicate_listings(fresh.apply_freshness_decay(scorer.score_listings(cands), now_ts=now_ts)).admitted_slots


class TestDistrictMixQuota(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = DistrictMixQuotaService()

    def test_hamilton_district_quota_conserves_exact_slate_size(self) -> None:
        # naive rounding across [0.40, 0.35, 0.25] or equal thirds breaks sum == slate_size
        plan = self.svc.compute_submarket_caps(
            slate_size=7,
            submarket_shares={"core_school": 1.0, "metro_commute": 1.0, "riverside_new": 1.0},
        )
        self.assertTrue(plan.strictly_conserved)
        self.assertEqual(plan.allocated_total, 7)
        self.assertEqual(sorted(a.allocated_units for a in plan.allocations.values()), [2, 2, 3])

    def test_conservation_across_arbitrary_slate_sizes(self) -> None:
        # exact Decimal remainder distribution preserves allocated_total == slate_size
        shares = {"core_school": 0.40, "metro_commute": 0.35, "riverside_new": 0.25}
        for size in (1, 2, 3, 5, 8, 11, 19, 29):
            plan = self.svc.compute_submarket_caps(slate_size=size, submarket_shares=shares)
            self.assertTrue(plan.strictly_conserved)
            self.assertEqual(plan.allocated_total, size)

    def test_zero_slate_size_produces_conserved_zero_plan(self) -> None:
        plan = self.svc.compute_submarket_caps(slate_size=0, submarket_shares={"core_school": 0.5, "metro_commute": 0.5})
        self.assertTrue(plan.strictly_conserved)
        self.assertEqual(plan.allocated_total, 0)

    def test_enforce_district_mix_caps_dominant_district_and_backfills(self) -> None:
        slots = _dedup_slots(["core_school", "core_school", "core_school", "core_school", "metro_commute"])
        strat = TourStrategyBundle(
            "urban_buyer_primary", 1, "dq_1", {"historical_tour_ctr": 1.0}, 0.06, 1.2, 2.4, 0.1,
            DropFreshnessConfig(5.0, 0.38, 0.02), CompoundDedupConfig(3, 1, {}),
            DistrictQuotaConfig(4, {"core_school": 0.5, "metro_commute": 0.25, "riverside_new": 0.25}),
            AgentFatigueConfig(2, 0.3),
        )
        res = self.svc.enforce_district_mix(slots, strategy=strat, target_slate=4)
        self.assertEqual(len(res.mixed_slots), 4)
        self.assertGreaterEqual(res.backfill_moves, 1)
        self.assertEqual([s.position for s in res.mixed_slots], [1, 2, 3, 4])

    def test_empty_slots_mix_is_safe(self) -> None:
        res = self.svc.enforce_district_mix([], target_slate=5)
        self.assertEqual(res.mixed_slots, [])
        self.assertEqual(res.cap_plan.allocated_total, 0)

    def test_strategy_invalidation_clears_quota_plan_cache(self) -> None:
        # strategy config_hash invalidation resets district_mix_quota cache
        slots = _dedup_slots(["core_school", "metro_commute", "riverside_new"])
        strat = TourStrategyBundle(
            "urban_buyer_primary", 1, "dq_old", {"historical_tour_ctr": 1.0}, 0.06, 1.2, 2.4, 0.1,
            DropFreshnessConfig(5.0, 0.38, 0.02), CompoundDedupConfig(3, 1, {}),
            DistrictQuotaConfig(3, {"core_school": 0.4, "metro_commute": 0.4, "riverside_new": 0.2}),
            AgentFatigueConfig(2, 0.3),
        )
        self.svc.enforce_district_mix(slots, strategy=strat, target_slate=3)
        self.assertEqual(self.svc.cached_hash, "dq_old")
        self.svc.on_strategy_invalidated("dq_new")
        self.assertEqual(self.svc.cached_hash, "")
        self.assertEqual(self.svc.cache_resets, 2)


if __name__ == "__main__":
    unittest.main()
