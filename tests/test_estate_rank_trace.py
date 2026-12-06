from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from estate_tour_rank.agent_fatigue_guard import AgentFatigueGuardService
from estate_tour_rank.compound_dedup_win import CompoundDedupWinService
from estate_tour_rank.core.tour_persistence import TourSqliteBridge
from estate_tour_rank.estate_rank_trace import EstateRankTraceService
from estate_tour_rank.listing_value_scorer import ListingCandidate, ListingValueScorerService
from estate_tour_rank.price_drop_freshness import PriceDropFreshnessService


def _build_slate(pairs: list[tuple[str, str]], now_ts: int = 1733400000):
    scorer = ListingValueScorerService()
    fresh = PriceDropFreshnessService()
    dedup = CompoundDedupWinService()
    fatigue = AgentFatigueGuardService()
    cands = [
        ListingCandidate.from_raw(
            {
                "listing_id": lid,
                "compound_id": cmp_id,
                "submarket": "core_school",
                "agent_id": f"ag_{i}",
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
        for i, (lid, cmp_id) in enumerate(pairs)
    ]
    admitted = dedup.deduplicate_listings(fresh.apply_freshness_decay(scorer.score_listings(cands), now_ts=now_ts)).admitted_slots
    return fatigue.apply_fatigue_guard(admitted).final_slate


class TestEstateRankTrace(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.bridge = TourSqliteBridge(Path(self.tmp.name) / "trace.db")
        self.tracer = EstateRankTraceService(self.bridge)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_zero_booked_labels_guard_avoids_zero_division(self) -> None:
        # empty booked_ids returns ZERO_BOOKED_LABELS cleanly without IDCG division by zero
        slate = _build_slate([("a1", "cmp_1"), ("a2", "cmp_2")])
        rep, _ = self.tracer.evaluate_and_trace(
            trace_req_id="tr-zero-lbl",
            strategy_id="urban_buyer_primary",
            slate=slate,
            vetoed_count=0,
            booked_ids=[],
            revision_no=1,
            config_hash="h1",
        )
        self.assertEqual(rep.eval_status, "ZERO_BOOKED_LABELS")
        self.assertEqual(rep.ndcg_at_k, 0.0)
        self.assertEqual(rep.hit_rate_at_k, 0.0)
        self.assertEqual(rep.empty_label_count, 1)

    def test_empty_slate_returns_empty_tour_slate_status(self) -> None:
        # empty final slate returns EMPTY_TOUR_SLATE without zero division
        rep, _ = self.tracer.evaluate_and_trace(
            trace_req_id="tr-empty",
            strategy_id="urban_buyer_primary",
            slate=[],
            vetoed_count=2,
            booked_ids=["a1"],
            revision_no=1,
            config_hash="h1",
        )
        self.assertEqual(rep.eval_status, "EMPTY_TOUR_SLATE")
        self.assertEqual(rep.compound_diversity_ratio, 0.0)

    def test_ideal_hits_yield_ndcg_one_and_mrr_one(self) -> None:
        slate = _build_slate([("a1", "cmp_1"), ("a2", "cmp_2"), ("a3", "cmp_3")])
        rep, _ = self.tracer.evaluate_and_trace(
            trace_req_id="tr-ideal",
            strategy_id="urban_buyer_primary",
            slate=slate,
            vetoed_count=0,
            booked_ids=["a1", "a2"],
            revision_no=1,
            config_hash="h1",
        )
        self.assertEqual(rep.eval_status, "OK")
        self.assertAlmostEqual(rep.ndcg_at_k, 1.0, places=6)
        self.assertAlmostEqual(rep.mrr, 1.0, places=6)
        self.assertAlmostEqual(rep.hit_rate_at_k, 1.0, places=6)

    def test_zero_hits_in_slate_reports_zero_hits_status(self) -> None:
        slate = _build_slate([("a1", "cmp_1"), ("a2", "cmp_2")])
        rep, _ = self.tracer.evaluate_and_trace(
            trace_req_id="tr-miss",
            strategy_id="urban_buyer_primary",
            slate=slate,
            vetoed_count=0,
            booked_ids=["a99"],
            revision_no=1,
            config_hash="h1",
        )
        self.assertEqual(rep.eval_status, "ZERO_HITS_IN_SLATE")
        self.assertEqual(rep.ndcg_at_k, 0.0)
        self.assertEqual(rep.mrr, 0.0)

    def test_compound_diversity_ratio_reflects_unique_compounds(self) -> None:
        unique_slate = _build_slate([("a1", "cmp_1"), ("a2", "cmp_2"), ("a3", "cmp_3")])
        dup_slate = _build_slate([("a1", "cmp_1"), ("a2", "cmp_1"), ("a3", "cmp_1")])
        rep_u, _ = self.tracer.evaluate_and_trace("u", "s", unique_slate, 0, ["a1"], 1, "h1", persist=False)
        rep_d, _ = self.tracer.evaluate_and_trace("d", "s", dup_slate, 0, ["a1"], 1, "h1", persist=False)
        self.assertAlmostEqual(rep_u.compound_diversity_ratio, 1.0, places=6)
        self.assertLess(rep_d.compound_diversity_ratio, 0.5)

    def test_trace_persistence_to_sqlite_wal(self) -> None:
        slate = _build_slate([("a1", "cmp_1"), ("a2", "cmp_2")])
        _, tid = self.tracer.evaluate_and_trace(
            trace_req_id="tr-wal",
            strategy_id="urban_buyer_primary",
            slate=slate,
            vetoed_count=1,
            booked_ids=["a1"],
            revision_no=3,
            config_hash="hash_rev3",
        )
        self.assertIsNotNone(tid)
        traces = self.tracer.recent_traces(limit=5)
        self.assertEqual(len(traces), 1)
        self.assertEqual(traces[0].revision_no, 3)
        self.assertEqual(traces[0].config_hash, "hash_rev3")


if __name__ == "__main__":
    unittest.main()
