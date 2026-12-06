from __future__ import annotations

import unittest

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


def _fresh_batch(specs: list[tuple[str, str, float, bool, float]], now_ts: int = 1733400000):
    scorer = ListingValueScorerService()
    fresh_svc = PriceDropFreshnessService()
    cands = [
        ListingCandidate.from_raw(
            {
                "listing_id": lid,
                "compound_id": cmp_id,
                "submarket": "core_school",
                "agent_id": f"ag_{lid}",
                "floor_band": "mid",
                "verified": verified,
                "drop_ts": now_ts - 3600 if drop_pct > 0 else 0,
                "drop_expiry_ts": now_ts + 86400 * 3 if drop_pct > 0 else 0,
                "price_drop_pct": drop_pct,
                "click_pos": 1,
                "historical_tour_ctr": ctr,
                "school_district_score": 0.88,
                "price_per_sqm_edge": 0.82,
                "layout_fit": 0.85,
                "transit_access": 0.85,
                "commute_km": 3.0,
            }
        )
        for lid, cmp_id, ctr, verified, drop_pct in specs
    ]
    return fresh_svc.apply_freshness_decay(scorer.score_listings(cands), now_ts=now_ts)


def _strategy(prios: dict[str, int], span: int = 3, max_cmp: int = 1, cfg_hash: str = "h1"):
    return TourStrategyBundle(
        strategy_id="urban_buyer_primary",
        revision_no=1,
        config_hash=cfg_hash,
        model_weights={"historical_tour_ctr": 1.3},
        ips_min_propensity=0.06,
        calibration_tau=1.2,
        ood_energy_limit=2.4,
        min_deal_prob_floor=0.10,
        drop_freshness=DropFreshnessConfig(5.0, 0.38, 0.02),
        compound_dedup=CompoundDedupConfig(span, max_cmp, prios),
        district_quota=DistrictQuotaConfig(8, {"core_school": 1.0}),
        agent_fatigue=AgentFatigueConfig(2, 0.30),
    )


class TestCompoundDedupWin(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = CompoundDedupWinService()

    def test_deterministic_constraint_priority_independent_of_order(self) -> None:
        # reordering constraint_priorities dict or shuffling candidates produces identical dedup order
        items = _fresh_batch(
            [
                ("a1", "cmp_a", 0.32, True, 0.06),
                ("a2", "cmp_a", 0.30, True, 0.06),
                ("b1", "cmp_b", 0.28, True, 0.03),
                ("c1", "cmp_c", 0.25, True, 0.0),
            ]
        )
        s1 = _strategy({"unverified_listing_veto": 110, "urgent_drop_preserve": 85, "compound_window_dedup": 65, "floor_repeat_damp": 35})
        s2 = _strategy({"floor_repeat_damp": 35, "compound_window_dedup": 65, "urgent_drop_preserve": 85, "unverified_listing_veto": 110})
        out1 = self.svc.deduplicate_listings(items, strategy=s1)
        out2 = self.svc.deduplicate_listings(list(reversed(items)), strategy=s2)
        ids1 = [s.fresh_listing.valued.listing.listing_id for s in out1.admitted_slots]
        ids2 = [s.fresh_listing.valued.listing.listing_id for s in out2.admitted_slots]
        self.assertEqual(ids1, ids2)

    def test_urgent_drop_preserve_beats_compound_dedup_when_priority_higher(self) -> None:
        # urgent_drop_preserve (85) dominates compound_window_dedup (65)
        items = _fresh_batch(
            [
                ("a1", "cmp_a", 0.34, True, 0.07),
                ("a2", "cmp_a", 0.32, True, 0.07),
                ("b1", "cmp_b", 0.22, True, 0.0),
            ]
        )
        strat = _strategy({"urgent_drop_preserve": 85, "compound_window_dedup": 65}, span=3, max_cmp=1)
        out = self.svc.deduplicate_listings(items, strategy=strat)
        notes = [n for n in out.conflict_notes if n.listing_id == "a2"]
        self.assertEqual(len(notes), 1)
        self.assertEqual(notes[0].dominant_constraint, "urgent_drop_preserve")

    def test_compound_sliding_window_demotes_duplicate_compound(self) -> None:
        items = _fresh_batch(
            [
                ("a1", "cmp_a", 0.35, True, 0.0),
                ("a2", "cmp_a", 0.34, True, 0.0),
                ("b1", "cmp_b", 0.30, True, 0.0),
            ]
        )
        strat = _strategy({"compound_window_dedup": 95, "urgent_drop_preserve": 50}, span=3, max_cmp=1)
        out = self.svc.deduplicate_listings(items, strategy=strat)
        ids = [s.fresh_listing.valued.listing.listing_id for s in out.admitted_slots]
        self.assertEqual(ids[:2], ["a1", "b1"])

    def test_unverified_listings_are_vetoed(self) -> None:
        items = _fresh_batch(
            [
                ("bad", "cmp_a", 0.90, False, 0.10),
                ("good", "cmp_b", 0.25, True, 0.0),
            ]
        )
        out = self.svc.deduplicate_listings(items)
        self.assertEqual([s.fresh_listing.valued.listing.listing_id for s in out.admitted_slots], ["good"])
        self.assertEqual([v.valued.listing.listing_id for v in out.vetoed_listings], ["bad"])

    def test_limit_caps_admitted_slots(self) -> None:
        items = _fresh_batch([("a", "cmp_a", 0.3, True, 0.0), ("b", "cmp_b", 0.28, True, 0.0), ("c", "cmp_c", 0.26, True, 0.0)])
        out = self.svc.deduplicate_listings(items, limit=2)
        self.assertEqual(len(out.admitted_slots), 2)

    def test_strategy_invalidation_resets_compound_priority_cache(self) -> None:
        # strategy config_hash invalidation resets compound_dedup_win priority cache
        items = _fresh_batch([("a", "cmp_a", 0.3, True, 0.0)])
        self.svc.deduplicate_listings(items, strategy=_strategy({"compound_window_dedup": 65}, cfg_hash="hash_v1"))
        self.assertEqual(self.svc.cached_hash, "hash_v1")
        self.svc.on_strategy_invalidated("hash_v2")
        self.assertEqual(self.svc.cached_hash, "")
        self.assertEqual(self.svc.cache_resets, 2)


if __name__ == "__main__":
    unittest.main()
