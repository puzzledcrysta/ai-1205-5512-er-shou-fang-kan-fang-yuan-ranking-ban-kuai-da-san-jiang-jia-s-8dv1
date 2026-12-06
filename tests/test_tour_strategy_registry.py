from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from estate_tour_rank.core.tour_persistence import (
    ListingPayloadError,
    OptimisticRevisionCollision,
    TourSqliteBridge,
)
from estate_tour_rank.tour_strategy_registry import TourStrategyRegistryService


def _base_strategy() -> dict[str, object]:
    return {
        "strategy_id": "urban_buyer_primary",
        "model_weights": {"historical_tour_ctr": 1.3, "school_district_score": 0.95},
        "ips_min_propensity": 0.06,
        "calibration_tau": 1.2,
        "ood_energy_limit": 2.4,
        "min_deal_prob_floor": 0.1,
        "drop_freshness": {"half_life_days": 5.0, "urgent_drop_boost": 0.38, "min_drop_pct": 0.02},
        "compound_dedup": {"window_span": 3, "max_per_compound": 1, "constraint_priorities": {"compound_window_dedup": 65}},
        "district_quota": {"slate_size": 8, "submarket_shares": {"core_school": 0.5, "metro_commute": 0.5}},
        "agent_fatigue": {"max_listings_per_agent": 2, "fatigue_decay_rate": 0.3},
    }


class TestTourStrategyRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.bridge = TourSqliteBridge(root / "tour.db")
        self.snapshot = root / "tour_snap.json"
        self.registry = TourStrategyRegistryService(self.bridge, self.snapshot)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_wal_enabled_and_atomic_snapshot_synced(self) -> None:
        self.assertEqual(self.bridge.wal_status(), "wal")
        bundle = self.registry.bootstrap_dict(_base_strategy())
        self.assertEqual(bundle.revision_no, 1)
        disk = json.loads(self.snapshot.read_text(encoding="utf-8"))
        self.assertEqual(disk["config_hash"], bundle.config_hash)

    def test_stale_revision_raises_optimistic_collision(self) -> None:
        self.registry.bootstrap_dict(_base_strategy())
        self.registry.bump_strategy("urban_buyer_primary", {"calibration_tau": 1.45}, expected_revision=1)
        with self.assertRaises(OptimisticRevisionCollision):
            self.registry.bump_strategy("urban_buyer_primary", {"calibration_tau": 1.8}, expected_revision=1)

    def test_bump_and_rollback_emit_config_hash_invalidations(self) -> None:
        # bump and rollback compute new SHA-256 config_hash and notify downstream invalidation hooks
        seen: list[str] = []
        self.registry.subscribe_invalidation(seen.append)
        r1 = self.registry.bootstrap_dict(_base_strategy())
        r2 = self.registry.bump_strategy("urban_buyer_primary", {"calibration_tau": 1.65}, expected_revision=1)
        self.assertNotEqual(r1.config_hash, r2.config_hash)
        rolled = self.registry.rollback_strategy("urban_buyer_primary", target_revision=1, expected_current_revision=2)
        self.assertEqual(rolled.revision_no, 1)
        self.assertEqual(rolled.config_hash, r1.config_hash)
        self.assertEqual(seen, [r1.config_hash, r2.config_hash, r1.config_hash])

    def test_invalid_tau_or_empty_weights_rejected(self) -> None:
        self.registry.bootstrap_dict(_base_strategy())
        with self.assertRaises(ListingPayloadError):
            self.registry.bump_strategy("urban_buyer_primary", {"calibration_tau": -1.0}, expected_revision=1)
        with self.assertRaises(ListingPayloadError):
            self.registry.bump_strategy("urban_buyer_primary", {"model_weights": {}}, expected_revision=1)

    def test_list_revisions_tracks_current_flag(self) -> None:
        self.registry.bootstrap_dict(_base_strategy())
        self.registry.bump_strategy("urban_buyer_primary", {"calibration_tau": 1.5}, expected_revision=1)
        revs = self.registry.list_revisions("urban_buyer_primary")
        self.assertEqual([r.revision_no for r in revs], [1, 2])
        self.assertFalse(revs[0].is_current)
        self.assertTrue(revs[1].is_current)

    def test_rebootstrap_preserves_persisted_revision(self) -> None:
        self.registry.bootstrap_dict(_base_strategy())
        r2 = self.registry.bump_strategy("urban_buyer_primary", {"ips_min_propensity": 0.12}, expected_revision=1)
        restarted = TourStrategyRegistryService(self.bridge, self.snapshot)
        loaded = restarted.bootstrap_dict(_base_strategy())
        self.assertEqual(loaded.revision_no, 2)
        self.assertEqual(loaded.config_hash, r2.config_hash)


if __name__ == "__main__":
    unittest.main()
