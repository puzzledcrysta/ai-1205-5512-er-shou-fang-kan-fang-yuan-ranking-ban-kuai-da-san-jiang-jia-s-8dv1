from __future__ import annotations

import unittest

from estate_tour_rank.agent_fatigue_guard import AgentFatigueGuardService
from estate_tour_rank.compound_dedup_win import CompoundDedupWinService
from estate_tour_rank.listing_value_scorer import ListingCandidate, ListingValueScorerService
from estate_tour_rank.price_drop_freshness import PriceDropFreshnessService
from estate_tour_rank.tour_strategy_registry.contracts import (
    AgentFatigueConfig,
    CompoundDedupConfig,
    DistrictQuotaConfig,
    DropFreshnessConfig,
    TourStrategyBundle,
)


def _dedup_for_agents(agents: list[str], now_ts: int = 1733400000):
    scorer = ListingValueScorerService()
    fresh = PriceDropFreshnessService()
    dedup = CompoundDedupWinService()
    cands = [
        ListingCandidate.from_raw(
            {
                "listing_id": f"apt_{i}",
                "compound_id": f"cmp_{i}",
                "submarket": "core_school",
                "agent_id": ag,
                "floor_band": "mid",
                "verified": True,
                "drop_ts": 0,
                "drop_expiry_ts": 0,
                "price_drop_pct": 0.0,
                "click_pos": 1,
                "historical_tour_ctr": 0.34 - i * 0.02,
                "school_district_score": 0.85,
                "price_per_sqm_edge": 0.80,
                "layout_fit": 0.82,
                "transit_access": 0.84,
                "commute_km": 3.0,
            }
        )
        for i, ag in enumerate(agents)
    ]
    return dedup.deduplicate_listings(fresh.apply_freshness_decay(scorer.score_listings(cands), now_ts=now_ts)).admitted_slots


def _fatigue_strategy(max_per_agent: int, decay_rate: float, cfg_hash: str):
    return TourStrategyBundle(
        "urban_buyer_primary", 1, cfg_hash, {"historical_tour_ctr": 1.0}, 0.06, 1.2, 2.4, 0.1,
        DropFreshnessConfig(5.0, 0.38, 0.02), CompoundDedupConfig(3, 1, {}),
        DistrictQuotaConfig(8, {"core_school": 1.0}),
        AgentFatigueConfig(max_listings_per_agent=max_per_agent, fatigue_decay_rate=decay_rate),
    )


class TestAgentFatigueGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = AgentFatigueGuardService()

    def test_third_listing_by_same_agent_is_penalized_and_demoted(self) -> None:
        slots = _dedup_for_agents(["ag_chen", "ag_chen", "ag_chen", "ag_lin"])
        rep = self.svc.apply_fatigue_guard(slots, strategy=_fatigue_strategy(2, 0.45, "fg1"))
        ids = [s.dedup_slot.fresh_listing.valued.listing.listing_id for s in rep.final_slate]
        self.assertEqual(ids, ["apt_0", "apt_3", "apt_1", "apt_2"])
        self.assertEqual(rep.penalized_count, 1)
        self.assertTrue(rep.final_slate[3].fatigue_penalized)

    def test_agent_counts_match_slate_totals(self) -> None:
        slots = _dedup_for_agents(["ag_a", "ag_b", "ag_a"])
        rep = self.svc.apply_fatigue_guard(slots)
        self.assertEqual(rep.agent_counts, {"ag_a": 2, "ag_b": 1})
        self.assertEqual(rep.penalized_count, 0)

    def test_max_one_listing_per_agent_penalizes_second_occurrence(self) -> None:
        slots = _dedup_for_agents(["ag_a", "ag_a"])
        rep = self.svc.apply_fatigue_guard(slots, strategy=_fatigue_strategy(1, 0.30, "fg2"))
        self.assertEqual(rep.final_slate[0].agent_exposure_index, 1)
        self.assertEqual(rep.final_slate[1].agent_exposure_index, 2)
        self.assertAlmostEqual(rep.final_slate[1].fatigue_multiplier, 0.70, places=4)

    def test_zero_decay_rate_disables_penalty(self) -> None:
        slots = _dedup_for_agents(["ag_a", "ag_a", "ag_a"])
        rep = self.svc.apply_fatigue_guard(slots, strategy=_fatigue_strategy(1, 0.0, "fg3"))
        self.assertTrue(all(s.fatigue_multiplier == 1.0 for s in rep.final_slate))

    def test_empty_slate_handled_cleanly(self) -> None:
        rep = self.svc.apply_fatigue_guard([])
        self.assertEqual(rep.final_slate, [])
        self.assertEqual(rep.agent_counts, {})

    def test_strategy_invalidation_resets_fatigue_decay_cache(self) -> None:
        # strategy config_hash invalidation resets agent_fatigue_guard decay LUT
        slots = _dedup_for_agents(["ag_a", "ag_b"])
        self.svc.apply_fatigue_guard(slots, strategy=_fatigue_strategy(2, 0.30, "fg_v1"))
        self.assertEqual(self.svc.cached_hash, "fg_v1")
        self.svc.on_strategy_invalidated("fg_v2")
        self.assertEqual(self.svc.cached_hash, "")
        self.assertEqual(self.svc.cache_resets, 2)


if __name__ == "__main__":
    unittest.main()
