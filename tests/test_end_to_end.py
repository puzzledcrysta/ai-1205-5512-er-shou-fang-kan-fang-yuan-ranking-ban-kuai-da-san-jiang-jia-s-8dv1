from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from estate_tour_rank import EstateTourOrchestrator, resolve_sample_dir
from estate_tour_rank.core.tour_persistence import read_json_mapping
from estate_tour_rank.server import make_estate_server


class TestEndToEndEstateTourRank(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.orch = EstateTourOrchestrator(
            db_file=self.root / "e2e_estate.db",
            snapshot_file=self.root / "e2e_strategy.json",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_end_to_end_tour_sorting_and_quota_conservation(self) -> None:
        out = self.orch.run_sample_pool("resale_listings_pool.json")
        self.assertEqual(out["revision_no"], 1)
        self.assertTrue(out["quota_strictly_conserved"])
        self.assertEqual(out["eval_report"]["eval_status"], "OK")
        self.assertGreater(len(out["ranked_slate"]), 0)

    def test_strategy_bump_invalidates_three_downstream_caches_and_traces(self) -> None:
        # tour_strategy_registry revision bump invalidates compound_dedup, district_quota, fatigue_guard caches
        r1 = self.orch.run_sample_pool("resale_listings_pool.json")
        resets_before = dict(r1["cache_resets"])

        new_bundle = self.orch.strategy_registry.bump_strategy(
            strategy_id="urban_buyer_primary",
            updates={
                "compound_dedup": {
                    "window_span": 4,
                    "max_per_compound": 1,
                    "constraint_priorities": {"unverified_listing_veto": 110, "urgent_drop_preserve": 85, "compound_window_dedup": 95, "floor_repeat_damp": 35},
                },
                "district_quota": {
                    "slate_size": 6,
                    "submarket_shares": {"core_school": 0.35, "metro_commute": 0.35, "riverside_new": 0.30},
                },
                "agent_fatigue": {"max_listings_per_agent": 1, "fatigue_decay_rate": 0.45},
            },
            expected_revision=1,
            change_tag="e2e_bump",
        )
        r2 = self.orch.run_sample_pool("resale_listings_pool.json")
        self.assertEqual(r2["revision_no"], 2)
        self.assertEqual(r2["config_hash"], new_bundle.config_hash)
        self.assertNotEqual(r1["config_hash"], r2["config_hash"])
        for mod in ("compound_dedup", "district_quota", "fatigue_guard"):
            self.assertGreater(r2["cache_resets"][mod], resets_before[mod])
        traces = self.orch.trace_service.recent_traces(limit=5)
        self.assertEqual(traces[0].config_hash, new_bundle.config_hash)

    def test_degraded_pool_vetoes_unverified_expires_drop_and_clamps_ood(self) -> None:
        out = self.orch.run_sample_pool("degraded_listings_pool.json")
        vetoed_ids = [v["listing_id"] for v in out["vetoed_listings"]]
        self.assertEqual(vetoed_ids, ["apt_unverified"])
        slate_map = {item["listing_id"]: item for item in out["ranked_slate"]}
        self.assertFalse(slate_map["apt_expired_drop_edge"]["active_price_drop"])
        self.assertEqual(slate_map["apt_expired_drop_edge"]["drop_status"], "drop_window_expired")
        self.assertTrue(slate_map["apt_ood_outlier"]["ood_flagged"])
        self.assertEqual(out["eval_report"]["eval_status"], "ZERO_BOOKED_LABELS")

    def test_cli_demo_and_degraded_run_cleanly(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        env = {"PYTHONPATH": str(repo_root / "src"), "PATH": "/usr/bin:/bin:/usr/local/bin"}
        for subcmd in ("demo", "degraded"):
            proc = subprocess.run(
                [sys.executable, "-m", "estate_tour_rank.cli", subcmd],
                cwd=str(repo_root),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            doc = json.loads(proc.stdout)
            self.assertEqual(doc["mode"], subcmd)

    def test_live_http_server_routes_healthz_and_domain_apis(self) -> None:
        srv = make_estate_server(
            listen_host="127.0.0.1",
            listen_port=0,
            db_file=self.root / "http.db",
            snapshot_file=self.root / "http_snap.json",
        )
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            def call_api(method: str, path: str, body: dict | None = None):
                data = json.dumps(body).encode("utf-8") if body is not None else None
                headers = {"Content-Type": "application/json"} if body is not None else {}
                req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method)
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))

            st, health = call_api("GET", "/healthz")
            self.assertEqual(st, 200)
            self.assertEqual(health["wal_status"], "wal")

            st, routes_doc = call_api("GET", "/routes")
            self.assertEqual(st, 200)
            self.assertGreaterEqual(len(routes_doc["routes"]), 8)

            pool = read_json_mapping(resolve_sample_dir() / "resale_listings_pool.json")
            st, sorted_res = call_api("POST", "/api/v1/tours/sort", pool)
            self.assertEqual(st, 200)
            self.assertEqual(sorted_res["revision_no"], 1)

            cal_set = read_json_mapping(resolve_sample_dir() / "tour_calibration_set.json")
            st, cal_res = call_api("POST", "/api/v1/tours/calibrate", cal_set)
            self.assertEqual(st, 200)
            self.assertIn("optimal_tau", cal_res["calibration_report"])

            st, bumped = call_api(
                "POST",
                "/api/v1/strategy/bump",
                {"strategy_id": "urban_buyer_primary", "expected_revision": 1, "updates": {"calibration_tau": 1.55}},
            )
            self.assertEqual(st, 200)
            self.assertEqual(bumped["revision_no"], 2)

            st, traces = call_api("GET", "/api/v1/traces/recent?limit=5")
            self.assertEqual(st, 200)
            self.assertEqual(len(traces["traces"]), 1)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_http_strategy_bump_conflict_returns_409(self) -> None:
        srv = make_estate_server(
            listen_host="127.0.0.1",
            listen_port=0,
            db_file=self.root / "conflict.db",
            snapshot_file=self.root / "conflict_snap.json",
        )
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            payload = json.dumps(
                {"strategy_id": "urban_buyer_primary", "expected_revision": 42, "updates": {"calibration_tau": 1.5}}
            ).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/v1/strategy/bump",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req, timeout=5)
            self.assertEqual(ctx.exception.code, 409)
            ctx.exception.close()
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
