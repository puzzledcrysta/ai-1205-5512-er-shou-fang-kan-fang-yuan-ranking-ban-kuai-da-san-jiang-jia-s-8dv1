from __future__ import annotations

import unittest

from estate_tour_rank.listing_value_scorer import ListingCandidate, ListingValueScorerService
from estate_tour_rank.price_drop_freshness import DropWindowSpec, PriceDropFreshnessService


def _valued_with_drop(lid: str, drop_ts: int, expiry_ts: int, drop_pct: float = 0.06):
    scorer = ListingValueScorerService()
    cand = ListingCandidate.from_raw(
        {
            "listing_id": lid,
            "compound_id": "cmp_1",
            "submarket": "core_school",
            "agent_id": "ag_1",
            "floor_band": "mid",
            "verified": True,
            "drop_ts": drop_ts,
            "drop_expiry_ts": expiry_ts,
            "price_drop_pct": drop_pct,
            "click_pos": 2,
            "historical_tour_ctr": 0.25,
            "school_district_score": 0.88,
            "price_per_sqm_edge": 0.82,
            "layout_fit": 0.85,
            "transit_access": 0.85,
            "commute_km": 3.0,
        }
    )
    return scorer.score_listings([cand])[0]


class TestPriceDropFreshness(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = PriceDropFreshnessService()
        self.now_ts = 1733400000

    def test_half_open_drop_window_includes_start_and_excludes_expiry(self) -> None:
        # [drop_ts, expiry_ts) is active at drop_ts and expired at exact expiry_ts
        win = DropWindowSpec(drop_ts=self.now_ts - 3600, expiry_ts=self.now_ts)
        self.assertTrue(win.is_active_at(self.now_ts - 3600))
        self.assertFalse(win.is_active_at(self.now_ts))

        at_start = _valued_with_drop("at_start", drop_ts=self.now_ts, expiry_ts=self.now_ts + 86400)
        at_expiry = _valued_with_drop("at_expiry", drop_ts=self.now_ts - 86400, expiry_ts=self.now_ts)
        res = self.svc.apply_freshness_decay([at_start, at_expiry], now_ts=self.now_ts)
        self.assertTrue(res[0].active_price_drop)
        self.assertFalse(res[1].active_price_drop)
        self.assertEqual(res[1].drop_status, "drop_window_expired")
        self.assertGreater(res[0].freshness_multiplier, res[1].freshness_multiplier)

    def test_adjacent_age_buckets_partition_without_double_counting(self) -> None:
        # exact boundary 1.0 day belongs only to recent_72h [1.0, 3.0), not fresh_24h [0.0, 1.0)
        counts = self.svc.bucket_ages([0.0, 0.99, 1.0, 3.0, 7.0])
        self.assertEqual(counts["fresh_24h"], 2)
        self.assertEqual(counts["recent_72h"], 1)
        self.assertEqual(counts["mid_week"], 1)
        self.assertEqual(counts["aging"], 1)

    def test_fresher_drop_decays_slower_than_older_drop(self) -> None:
        fresh_drop = _valued_with_drop("fresh", drop_ts=self.now_ts - 3600, expiry_ts=self.now_ts + 86400 * 5)
        older_drop = _valued_with_drop("older", drop_ts=self.now_ts - 86400 * 4, expiry_ts=self.now_ts + 86400 * 5)
        res = self.svc.apply_freshness_decay([fresh_drop, older_drop], now_ts=self.now_ts)
        self.assertGreater(res[0].freshness_multiplier, res[1].freshness_multiplier)

    def test_below_min_drop_pct_gets_no_boost(self) -> None:
        tiny = _valued_with_drop("tiny", drop_ts=self.now_ts - 3600, expiry_ts=self.now_ts + 86400, drop_pct=0.005)
        res = self.svc.apply_freshness_decay([tiny], now_ts=self.now_ts)[0]
        self.assertFalse(res.active_price_drop)
        self.assertEqual(res.drop_status, "no_qualifying_drop")

    def test_future_drop_ts_is_not_yet_effective(self) -> None:
        future = _valued_with_drop("future", drop_ts=self.now_ts + 3600, expiry_ts=self.now_ts + 86400)
        res = self.svc.apply_freshness_decay([future], now_ts=self.now_ts)[0]
        self.assertFalse(res.active_price_drop)
        self.assertEqual(res.drop_status, "drop_not_yet_effective")

    def test_ood_listing_receives_damped_freshness_multiplier(self) -> None:
        scorer = ListingValueScorerService()
        ood = ListingCandidate.from_raw(
            {
                "listing_id": "ood_drop",
                "compound_id": "cmp_1",
                "submarket": "core_school",
                "agent_id": "ag_1",
                "floor_band": "mid",
                "verified": True,
                "drop_ts": self.now_ts - 3600,
                "drop_expiry_ts": self.now_ts + 86400,
                "price_drop_pct": 0.08,
                "click_pos": 1,
                "historical_tour_ctr": 75.0,
                "school_district_score": 50.0,
                "price_per_sqm_edge": -20.0,
                "layout_fit": 0.5,
                "transit_access": 0.5,
                "commute_km": 1.0,
            }
        )
        ood_val = scorer.score_listings([ood])[0]
        res = self.svc.apply_freshness_decay([ood_val], now_ts=self.now_ts)[0]
        self.assertLess(res.freshness_multiplier, 1.0)


if __name__ == "__main__":
    unittest.main()
