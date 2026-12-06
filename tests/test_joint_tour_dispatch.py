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
from estate_tour_rank.core.tour_persistence import (
    JointDispatchConflict,
    ListingPayloadError,
    read_json_mapping,
)
from estate_tour_rank.joint_tour_dispatch import (
    BATCH_FULL,
    BATCH_PARTIAL,
    REASON_AGENT_OVERLOAD,
    REASON_COMPOUND_SPACING,
    REASON_CONTENTION_EXHAUSTED,
    REASON_INSUFFICIENT_CANDIDATES,
    REASON_SUBMARKET_QUOTA,
    REASON_UNKNOWN_LISTING,
    BuyerRequirement,
    JointBatchRequest,
)
from estate_tour_rank.server import make_estate_server

NOW_TS = 1733400000


def _listing(
    lid: str,
    *,
    compound: str = "cmp_a",
    submarket: str = "core_school",
    agent: str = "ag_chen",
    verified: bool = True,
    ctr: float = 0.25,
    drop_pct: float = 0.0,
) -> dict:
    return {
        "listing_id": lid,
        "compound_id": compound,
        "submarket": submarket,
        "agent_id": agent,
        "floor_band": "mid",
        "verified": verified,
        "drop_ts": NOW_TS - 3600 if drop_pct > 0 else 0,
        "drop_expiry_ts": NOW_TS + 86400 * 3 if drop_pct > 0 else 0,
        "price_drop_pct": drop_pct,
        "click_pos": 1,
        "historical_tour_ctr": ctr,
        "school_district_score": 0.88,
        "price_per_sqm_edge": 0.82,
        "layout_fit": 0.85,
        "transit_access": 0.85,
        "commute_km": 3.0,
    }


def _buyer(
    buyer_id: str,
    ids: list[str],
    *,
    slots: int | None = None,
    max_agent: int = 2,
    window_span: int = 3,
    max_compound: int = 1,
    caps: dict | None = None,
) -> dict:
    return {
        "buyer_id": buyer_id,
        "candidate_listing_ids": ids,
        "slot_count": slots if slots is not None else len(ids),
        "max_per_agent": max_agent,
        "compound_window_span": window_span,
        "max_per_compound": max_compound,
        "submarket_caps": caps or {},
    }


def _batch(batch_ref: str, buyers: list[dict]) -> dict:
    return {"batch_ref": batch_ref, "now_ts": NOW_TS, "buyers": buyers}


class JointDispatchTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.orch = EstateTourOrchestrator(
            db_file=self.root / "joint.db",
            snapshot_file=self.root / "joint_snap.json",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def submit(self, doc: dict, **kwargs):
        return self.orch.submit_joint_batch(doc, listings=doc["listings"], **kwargs)

    def preview(self, doc: dict, **kwargs):
        return self.orch.preview_joint_batch(doc, listings=doc["listings"], **kwargs)


class TestJointDispatchEngine(JointDispatchTestBase):
    def test_request_parsing_rejects_empty_and_duplicate_inputs(self) -> None:
        with self.assertRaises(ListingPayloadError):
            JointBatchRequest.from_raw({"batch_ref": "b1", "now_ts": NOW_TS, "buyers": []})
        bad_buyer = _buyer("x", ["a"])
        bad_buyer["candidate_listing_ids"] = ["a", "a"]
        with self.assertRaises(ListingPayloadError):
            JointBatchRequest.from_raw(_batch("b2", [bad_buyer]))
        dup = _batch("b3", [_buyer("x", ["a"]), _buyer("x", ["b"])])
        with self.assertRaises(ListingPayloadError):
            JointBatchRequest.from_raw(dup)
        with self.assertRaises(ListingPayloadError):
            BuyerRequirement.from_raw({"buyer_id": "z", "candidate_listing_ids": ["a"], "slot_count": 2})

    def test_fully_satisfied_batch_locks_every_listing_exactly_once(self) -> None:
        listings = [
            _listing("a1", compound="cmp_a", agent="ag_1", submarket="core_school"),
            _listing("a2", compound="cmp_b", agent="ag_2", submarket="metro_commute"),
            _listing("b1", compound="cmp_c", agent="ag_3", submarket="core_school"),
            _listing("b2", compound="cmp_d", agent="ag_4", submarket="riverside_new"),
        ]
        doc = _batch(
            "full-1",
            [
                _buyer("buyer_a", ["a1", "a2"], slots=2),
                _buyer("buyer_b", ["b1", "b2"], slots=2),
            ],
        )
        doc["listings"] = listings
        out = self.submit(doc)
        self.assertEqual(out["batch_status"], BATCH_FULL)
        self.assertEqual(out["dispatched_buyer_count"], 2)
        locked = set(out["occupied_listing_ids"])
        self.assertEqual(locked, {"a1", "a2", "b1", "b2"})
        for itinerary in out["dispatched_itineraries"]:
            self.assertEqual(itinerary["slot_count"], len(itinerary["listing_ids"]))
            self.assertEqual(len(itinerary["listing_ids"]), len(set(itinerary["listing_ids"])))

    def test_listing_never_enters_two_buyer_itineraries_under_contention(self) -> None:
        listings = [
            _listing("shared_1", compound="cmp_a", agent="ag_1", ctr=0.30),
            _listing("shared_2", compound="cmp_b", agent="ag_2", ctr=0.28),
            _listing("only_b1", compound="cmp_c", agent="ag_3", ctr=0.20),
            _listing("only_b2", compound="cmp_d", agent="ag_4", ctr=0.18),
        ]
        # buyer_a can only use the two shared listings; buyer_b shares both plus two exclusives.
        doc = _batch(
            "contend-1",
            [
                _buyer("buyer_a", ["shared_1", "shared_2"], slots=2),
                _buyer("buyer_b", ["shared_1", "shared_2", "only_b1", "only_b2"], slots=2),
            ],
        )
        doc["listings"] = listings
        out = self.preview(doc)
        self.assertEqual(out["batch_status"], BATCH_FULL)
        assigned: dict[str, str] = {}
        for itinerary in out["dispatched_itineraries"]:
            for lid in itinerary["listing_ids"]:
                self.assertNotIn(lid, assigned, f"listing {lid} double-booked")
                assigned[lid] = itinerary["buyer_id"]
        # the shared listings can serve only one of the two buyers
        shared_owners = {assigned["shared_1"], assigned["shared_2"]}
        self.assertEqual(len(shared_owners), 1)
        # four distinct locks overall, none repeated
        self.assertEqual(len(out["occupied_listing_ids"]), 4)
        self.assertEqual(len(set(out["occupied_listing_ids"])), 4)
        self.assertEqual(self._occupancy_rows(), [])  # preview writes nothing

    def _occupancy_rows(self):
        from estate_tour_rank.core.tour_persistence import open_tour_db

        conn = open_tour_db(self.root / "joint.db")
        try:
            rows = conn.execute(
                "SELECT listing_id, dispatch_id, buyer_id FROM joint_tour_occupancy ORDER BY listing_id"
            ).fetchall()
        finally:
            conn.close()
        return [(r[0], r[1], r[2]) for r in rows]

    def test_overloaded_buyer_is_deferred_without_blocking_other_buyers(self) -> None:
        listings = [
            _listing("g1", compound="cmp_a", agent="ag_solo", ctr=0.30),
            _listing("g2", compound="cmp_b", agent="ag_solo", ctr=0.29),
            _listing("g3", compound="cmp_c", agent="ag_solo", ctr=0.28),
            _listing("ok1", compound="cmp_d", agent="ag_other", ctr=0.20),
            _listing("ok2", compound="cmp_e", agent="ag_other2", ctr=0.19),
        ]
        doc = _batch(
            "overload-1",
            [
                _buyer("blocked", ["g1", "g2", "g3"], slots=3, max_agent=1),
                _buyer("fine", ["ok1", "ok2"], slots=2),
            ],
        )
        doc["listings"] = listings
        out = self.submit(doc)
        self.assertEqual(out["batch_status"], BATCH_PARTIAL)
        rejection = out["rejections"][0]
        self.assertEqual(rejection["buyer_id"], "blocked")
        self.assertEqual(rejection["reason_code"], REASON_AGENT_OVERLOAD)
        fine = next(i for i in out["dispatched_itineraries"] if i["buyer_id"] == "fine")
        self.assertEqual(fine["listing_ids"], ["ok1", "ok2"])
        # the overloaded buyer's listings were never locked on its behalf
        self.assertNotIn("g1", out["occupied_listing_ids"])

    def test_compound_spacing_violation_is_rejected(self) -> None:
        listings = [
            _listing("c1", compound="cmp_same", agent="ag_1"),
            _listing("c2", compound="cmp_same", agent="ag_2"),
            _listing("c3", compound="cmp_same", agent="ag_3"),
        ]
        doc = _batch(
            "spacing-1",
            [_buyer("tight", ["c1", "c2", "c3"], slots=3, window_span=3, max_compound=1)],
        )
        doc["listings"] = listings
        out = self.submit(doc)
        self.assertEqual(out["dispatched_buyer_count"], 0)
        self.assertEqual(out["rejections"][0]["reason_code"], REASON_COMPOUND_SPACING)

    def test_relaxed_probe_attributes_spacing_even_when_agents_distinct(self) -> None:
        # Regression: distinct agents must not mask an infeasible compound window.
        listings = [
            _listing("a", compound="cmp_ca", agent="ag_1"),
            _listing("b", compound="cmp_cb", agent="ag_2"),
            _listing("c", compound="cmp_ca", agent="ag_3"),
        ]
        doc = _batch(
            "spacing-2",
            [_buyer("tight", ["a", "b", "c"], slots=3, window_span=3, max_compound=1)],
        )
        doc["listings"] = listings
        out = self.preview(doc)
        self.assertEqual(out["dispatched_buyer_count"], 0)
        rejection = out["rejections"][0]
        self.assertEqual(rejection["reason_code"], REASON_COMPOUND_SPACING)
        self.assertEqual(rejection["offender_listing_ids"], ["c"])

    def test_legal_compound_alternation_is_dispatched_inside_window(self) -> None:
        # span=2, max_per_compound=1 allows a-b-a alternation.
        listings = [
            _listing("a", compound="cmp_ca", agent="ag_1"),
            _listing("b", compound="cmp_cb", agent="ag_2"),
            _listing("c", compound="cmp_ca", agent="ag_3"),
        ]
        doc = _batch(
            "spacing-3",
            [_buyer("loose", ["a", "b", "c"], slots=3, window_span=2, max_compound=1)],
        )
        doc["listings"] = listings
        out = self.preview(doc)
        self.assertEqual(out["dispatched_buyer_count"], 1)
        compounds = out["dispatched_itineraries"][0]["compounds"]
        self.assertEqual(compounds, ["cmp_ca", "cmp_cb", "cmp_ca"])

    def test_submarket_quota_violation_is_rejected(self) -> None:
        listings = [
            _listing("s1", submarket="core_school", compound="c1", agent="a1"),
            _listing("s2", submarket="core_school", compound="c2", agent="a2"),
            _listing("s3", submarket="metro_commute", compound="c3", agent="a3"),
        ]
        doc = _batch(
            "quota-1",
            [_buyer("capped", ["s1", "s2", "s3"], slots=3, caps={"core_school": 1})],
        )
        doc["listings"] = listings
        out = self.submit(doc)
        self.assertEqual(out["rejections"][0]["reason_code"], REASON_SUBMARKET_QUOTA)

    def test_insufficient_and_unknown_candidate_reasons(self) -> None:
        listings = [_listing("only", compound="c1", agent="a1")]
        doc = _batch(
            "thin-1",
            [
                _buyer("thin", ["only"], slots=1),
                _buyer("ghost", ["missing_x", "missing_y"], slots=2),
            ],
        )
        doc["listings"] = listings
        out = self.submit(doc)
        reasons = {r["buyer_id"]: r["reason_code"] for r in out["rejections"]}
        self.assertEqual(reasons["ghost"], REASON_UNKNOWN_LISTING)
        # thin buyer is still satisfiable and gets the single slot
        self.assertEqual(out["dispatched_itineraries"][0]["buyer_id"], "thin")

        # One verified listing plus one unverified cannot fill two slots
        two_listings = listings + [_listing("blocked", compound="c2", agent="a2", verified=False)]
        hungry_doc = _batch("thin-2", [_buyer("hungry", ["only", "blocked"], slots=2)])
        hungry_doc["listings"] = two_listings
        hungry_out = self.preview(hungry_doc)
        self.assertEqual(hungry_out["dispatched_buyer_count"], 0)
        self.assertEqual(hungry_out["rejections"][0]["reason_code"], REASON_INSUFFICIENT_CANDIDATES)

    def test_independently_feasible_buyer_deferred_on_joint_contention(self) -> None:
        # Both buyers can only be served from the same two listings; one must lose.
        listings = [
            _listing("x1", compound="c1", agent="a1", ctr=0.30),
            _listing("x2", compound="c2", agent="a2", ctr=0.29),
        ]
        doc = _batch(
            "joint-contend",
            [
                _buyer("first", ["x1", "x2"], slots=2),
                _buyer("second", ["x1", "x2"], slots=2),
            ],
        )
        doc["listings"] = listings
        out = self.submit(doc)
        self.assertEqual(out["batch_status"], BATCH_PARTIAL)
        self.assertEqual(out["dispatched_buyer_count"], 1)
        rejection = out["rejections"][0]
        self.assertEqual(rejection["reason_code"], REASON_CONTENTION_EXHAUSTED)
        self.assertEqual(set(rejection["offender_listing_ids"]), {"x1", "x2"})

    def test_determinism_and_permutation_invariance(self) -> None:
        listings = [
            _listing("p1", compound="c1", agent="a1", ctr=0.25),
            _listing("p2", compound="c2", agent="a2", ctr=0.27),
            _listing("p3", compound="c3", agent="a3", ctr=0.23),
        ]
        buyers = [
            _buyer("b_one", ["p1", "p2", "p3"], slots=2),
            _buyer("b_two", ["p1", "p2"], slots=1),
        ]
        doc1 = _batch("det-1", buyers)
        doc1["listings"] = listings
        out1 = self.preview(doc1)

        shuffled = _batch("det-1", list(reversed(buyers)))
        shuffled["listings"] = list(reversed(listings))
        shuffled["buyers"][0]["candidate_listing_ids"] = list(
            reversed(shuffled["buyers"][0]["candidate_listing_ids"])
        )
        out2 = self.preview(shuffled)
        self.assertEqual(out1["dispatch_id"], out2["dispatch_id"])
        self.assertEqual(
            sorted(
                (i["buyer_id"], tuple(i["listing_ids"])) for i in out1["dispatched_itineraries"]
            ),
            sorted(
                (i["buyer_id"], tuple(i["listing_ids"])) for i in out2["dispatched_itineraries"]
            ),
        )

    def test_unverified_listings_are_never_dispatched(self) -> None:
        listings = [
            _listing("v1", compound="c1", agent="a1", verified=True),
            _listing("bad", compound="c2", agent="a2", verified=False, drop_pct=0.10),
        ]
        doc = _batch("verify-1", [_buyer("careful", ["v1", "bad"], slots=1)])
        doc["listings"] = listings
        out = self.submit(doc)
        ids = out["dispatched_itineraries"][0]["listing_ids"]
        self.assertEqual(ids, ["v1"])


class TestJointDispatchPersistence(JointDispatchTestBase):
    def test_rerun_same_batch_is_replay_and_adds_no_occupancy(self) -> None:
        listings = [
            _listing("r1", compound="c1", agent="a1"),
            _listing("r2", compound="c2", agent="a2"),
        ]
        doc = _batch("rerun-1", [_buyer("b", ["r1", "r2"], slots=2)])
        doc["listings"] = listings
        first = self.submit(doc)
        self.assertFalse(first["replayed"])
        second = self.submit(doc)
        self.assertTrue(second["replayed"])
        self.assertEqual(second["dispatch_id"], first["dispatch_id"])
        self.assertEqual(second["occupied_listing_ids"], first["occupied_listing_ids"])
        rows = self._count_occupancy()
        self.assertEqual(rows, 2)

    def _count_occupancy(self) -> int:
        from estate_tour_rank.core.tour_persistence import open_tour_db

        conn = open_tour_db(self.root / "joint.db")
        try:
            return int(conn.execute("SELECT COUNT(*) FROM joint_tour_occupancy").fetchone()[0])
        finally:
            conn.close()

    def test_explicit_idempotency_key_collision_replays_stored_batch(self) -> None:
        listings = [_listing("k1", compound="c1", agent="a1")]
        doc = _batch("idem-1", [_buyer("b", ["k1"], slots=1)])
        doc["listings"] = listings
        first = self.submit(doc, idempotency_key="fixed-key-001")
        second = self.submit(doc, idempotency_key="fixed-key-001")
        self.assertTrue(second["replayed"])
        self.assertEqual(first["dispatch_id"], second["dispatch_id"])

    def test_second_batch_cannot_take_already_occupied_listings(self) -> None:
        listings = [
            _listing("lock_1", compound="c1", agent="a1", ctr=0.30),
            _listing("lock_2", compound="c2", agent="a2", ctr=0.29),
            _listing("fresh", compound="c3", agent="a3", ctr=0.20),
        ]
        doc1 = _batch("cross-1", [_buyer("first", ["lock_1", "lock_2"], slots=2)])
        doc1["listings"] = listings
        self.submit(doc1)

        doc2 = _batch("cross-2", [_buyer("second", ["lock_1", "fresh"], slots=2)])
        doc2["listings"] = listings
        out2 = self.submit(doc2)
        # lock_1 is unavailable; second buyer cannot fill 2 slots and is deferred
        self.assertEqual(out2["dispatched_buyer_count"], 0)
        rejection = out2["rejections"][0]
        self.assertIn(rejection["reason_code"], (REASON_CONTENTION_EXHAUSTED, REASON_INSUFFICIENT_CANDIDATES))
        self.assertIn("lock_1", rejection["offender_listing_ids"])
        ledger = self.orch.joint_dispatch.occupied_listings()
        self.assertEqual(ledger, {"lock_1", "lock_2"})

    def test_concurrent_submissions_serialize_and_only_one_wins_contention(self) -> None:
        listings = [
            _listing("race_1", compound="c1", agent="a1"),
            _listing("race_2", compound="c2", agent="a2"),
        ]
        doc = _batch("race-batch", [_buyer("racer", ["race_1", "race_2"], slots=2)])
        doc["listings"] = listings
        outcomes: list[object] = []

        def worker() -> None:
            orch = EstateTourOrchestrator(
                db_file=self.root / "joint.db",
                snapshot_file=self.root / "joint_snap.json",
            )
            try:
                outcomes.append(orch.submit_joint_batch(doc, listings=listings))
            except JointDispatchConflict as exc:
                outcomes.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        # Every thread either replayed the stored batch or hit a conflict; occupancy stays at 2.
        self.assertEqual(len(outcomes), 4)
        payloads = [o for o in outcomes if isinstance(o, dict)]
        conflicts = [o for o in outcomes if isinstance(o, JointDispatchConflict)]
        self.assertGreaterEqual(len(payloads), 1)
        self.assertEqual(self._count_occupancy(), 2)
        for payload in payloads:
            self.assertEqual(set(payload["occupied_listing_ids"]), {"race_1", "race_2"})
        self.assertEqual(len(payloads) + len(conflicts), 4)

    def test_dispatched_itineraries_pass_full_hard_constraint_gate(self) -> None:
        sample = read_json_mapping(resolve_sample_dir() / "joint_tour_batch.json")
        out = self.submit(sample)
        all_locked: list[str] = []
        for itinerary in out["dispatched_itineraries"]:
            ids = itinerary["listing_ids"]
            all_locked.extend(ids)
            self.assertEqual(len(ids), len(set(ids)))
            for agent_id, count in itinerary["agent_counts"].items():
                self.assertLessEqual(count, 2)
        self.assertEqual(len(all_locked), len(set(all_locked)))


class TestJointDispatchHttpAndCli(JointDispatchTestBase):
    def test_http_batch_preview_submit_occupancy_and_routes(self) -> None:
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
            def call(method: str, path: str, body: dict | None = None):
                data = json.dumps(body).encode("utf-8") if body is not None else None
                headers = {"Content-Type": "application/json"} if body is not None else {}
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))

            st, routes = call("GET", "/routes")
            self.assertEqual(st, 200)
            paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/v1/joint-tours/batches", paths)

            sample = read_json_mapping(resolve_sample_dir() / "joint_tour_batch.json")
            st, preview = call("POST", "/api/v1/joint-tours/preview", sample)
            self.assertEqual(st, 200)
            self.assertEqual(preview["dispatched_buyer_count"], 2)
            # preview never writes occupancy
            st, occ_before = call("GET", "/api/v1/joint-tours/occupancy")
            self.assertEqual(occ_before["occupied_listing_ids"], [])

            st, submitted = call("POST", "/api/v1/joint-tours/batches", sample)
            self.assertEqual(st, 200)
            self.assertFalse(submitted["replayed"])
            st, replay = call("POST", "/api/v1/joint-tours/batches", sample)
            self.assertTrue(replay["replayed"])

            st, occ = call("GET", "/api/v1/joint-tours/occupancy")
            self.assertEqual(len(occ["occupied_listing_ids"]), 6)
            st, listing = call("GET", "/api/v1/joint-tours/batches?limit=5")
            self.assertEqual(len(listing["batches"]), 1)

            bad_payload = dict(sample)
            bad_payload["buyers"] = []
            try:
                call("POST", "/api/v1/joint-tours/batches", bad_payload)
                self.fail("expected 400 for empty buyers")
            except urllib.error.HTTPError as exc:
                self.assertEqual(exc.code, 400)
                exc.close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_cli_joint_batch_preview_and_submit(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        env = {"PYTHONPATH": str(repo_root / "src"), "PATH": "/usr/bin:/bin:/usr/local/bin"}
        batch_file = resolve_sample_dir() / "joint_tour_batch.json"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "estate_tour_rank.cli",
                "--db",
                str(self.root / "cli.db"),
                "--snapshot",
                str(self.root / "cli_snap.json"),
                "joint-batch",
                "--batch-file",
                str(batch_file),
            ],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        doc = json.loads(proc.stdout)
        self.assertEqual(doc["batch_ref"], "batch-pudong-school-001")
        self.assertEqual(doc["dispatched_buyer_count"], 2)
        self.assertIn("agent_overload", {r["reason_code"] for r in doc["rejections"]})


if __name__ == "__main__":
    unittest.main()
