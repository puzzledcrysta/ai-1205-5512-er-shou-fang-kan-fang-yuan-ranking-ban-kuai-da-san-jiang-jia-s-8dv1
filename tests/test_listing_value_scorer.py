from __future__ import annotations

import math
import unittest

from estate_tour_rank.core.tour_persistence import ListingPayloadError
from estate_tour_rank.listing_value_scorer import ListingCandidate, ListingValueScorerService


def _make_listing(
    listing_id: str,
    click_pos: int = 1,
    ctr: float = 0.24,
    school: float = 0.88,
    edge: float = 0.82,
) -> dict[str, object]:
    return {
        "listing_id": listing_id,
        "compound_id": "cmp_jinyang",
        "submarket": "core_school",
        "agent_id": "ag_chen",
        "floor_band": "mid",
        "verified": True,
        "drop_ts": 1733313600,
        "drop_expiry_ts": 1733659200,
        "price_drop_pct": 0.05,
        "click_pos": click_pos,
        "historical_tour_ctr": ctr,
        "school_district_score": school,
        "price_per_sqm_edge": edge,
        "layout_fit": 0.85,
        "transit_access": 0.84,
        "commute_km": 3.5,
    }


class TestListingValueScorer(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = ListingValueScorerService()

    def test_ips_click_position_debiasing_lifts_deep_position_listing(self) -> None:
        # identical historical CTR at click position 8 receives higher IPS multiplier than position 1
        top_pos = ListingCandidate.from_raw(_make_listing("pos1", click_pos=1, ctr=0.24))
        tail_pos = ListingCandidate.from_raw(_make_listing("pos8", click_pos=8, ctr=0.24))
        res = self.svc.score_listings([top_pos, tail_pos])
        self.assertGreater(res[1].ips_multiplier, res[0].ips_multiplier)
        self.assertGreater(res[1].debiased_ctr, res[0].debiased_ctr)
        self.assertGreater(res[1].raw_score, res[0].raw_score)

    def test_logsumexp_softmax_matches_decimal_oracle_at_extreme_logits(self) -> None:
        # +/-400 logits must never overflow or produce NaN and must match 50-digit Decimal oracle
        logits = [400.0, 399.1, -400.0, 397.5]
        probs = self.svc.softmax(logits, tau=1.1)
        oracle = self.svc.softmax_decimal_oracle(logits, tau=1.1)
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        for p, o in zip(probs, oracle):
            self.assertTrue(math.isfinite(p))
            self.assertLess(abs(p - o), 1e-6)

    def test_energy_ood_rejection_clamps_extreme_feature_spike(self) -> None:
        # synthetic OOD feature spike triggers ood_flagged and low probability clamping
        spike = ListingCandidate.from_raw(_make_listing("ood_apt", ctr=85.0, school=65.0, edge=-25.0))
        res = self.svc.score_listings([spike])[0]
        self.assertTrue(res.ood_flagged)
        self.assertEqual(res.fallback_tag, "ood_listing_clamped")
        self.assertLess(res.deal_probability, 0.15)

    def test_temperature_calibration_reduces_tour_ece(self) -> None:
        # temperature scaling reduces ECE on overconfident logits
        records = [
            {"scores": [5.8, 1.1, 0.3], "label": 0},
            {"scores": [4.9, 2.8, 0.2], "label": 1},
            {"scores": [0.9, 5.1, 0.4], "label": 1},
            {"scores": [4.3, 3.0, 0.4], "label": 1},
            {"scores": [0.3, 0.5, 5.4], "label": 2},
            {"scores": [4.0, 2.5, 0.5], "label": 0},
            {"scores": [0.8, 4.1, 2.3], "label": 2},
            {"scores": [5.2, 1.6, 0.3], "label": 0},
        ]
        rep = self.svc.calibrate_tau(records)
        self.assertGreater(rep.optimal_tau, 1.0)
        self.assertLess(rep.ece_after, rep.ece_before)

    def test_non_finite_listing_feature_raises_payload_error(self) -> None:
        bad = _make_listing("bad_nan")
        bad["school_district_score"] = float("nan")
        with self.assertRaises(ListingPayloadError):
            self.svc.parse_listings([bad])

    def test_empty_softmax_returns_empty(self) -> None:
        self.assertEqual(self.svc.softmax([]), [])


if __name__ == "__main__":
    unittest.main()
