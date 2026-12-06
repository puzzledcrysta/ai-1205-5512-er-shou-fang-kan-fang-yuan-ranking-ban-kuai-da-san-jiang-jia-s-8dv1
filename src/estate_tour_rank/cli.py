from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from estate_tour_rank import EstateTourOrchestrator, resolve_sample_dir, resolve_strategy_file
from estate_tour_rank.core.tour_persistence import EstateRankException, read_json_mapping


def _create_temp_orchestrator(db_opt: str | None, snap_opt: str | None, cfg_opt: str | None) -> tuple[EstateTourOrchestrator, tempfile.TemporaryDirectory[str] | None]:
    if db_opt:
        db_path = Path(db_opt)
        snap_path = Path(snap_opt) if snap_opt else db_path.with_suffix(".strategy.json")
        return EstateTourOrchestrator(db_path, snap_path, cfg_opt), None
    tmp_ctx = tempfile.TemporaryDirectory(prefix="estate_tour_")
    base = Path(tmp_ctx.name)
    orch = EstateTourOrchestrator(
        db_file=base / "estate_tour.db",
        snapshot_file=base / "tour_strategy_snapshot.json",
        strategy_file=cfg_opt or resolve_strategy_file(),
    )
    return orch, tmp_ctx


def cmd_demo(orch: EstateTourOrchestrator, _args: argparse.Namespace) -> dict[str, Any]:
    rev1_out = orch.run_sample_pool("resale_listings_pool.json")
    cal_doc = read_json_mapping(resolve_sample_dir() / "tour_calibration_set.json")
    cal_report = orch.value_scorer.calibrate_tau(cal_doc["records"])
    rev2 = orch.strategy_registry.bump_strategy(
        strategy_id="urban_buyer_primary",
        updates={
            "calibration_tau": cal_report.optimal_tau,
            "district_quota": {
                "slate_size": 7,
                "submarket_shares": {"core_school": 0.45, "metro_commute": 0.35, "riverside_new": 0.20},
            },
        },
        expected_revision=1,
        change_tag="cli_demo_bump",
    )
    rev2_out = orch.run_sample_pool("resale_listings_pool.json")
    return {
        "mode": "demo",
        "wal_status": orch.bridge.wal_status(),
        "calibration_report": asdict(cal_report),
        "rev1_result": rev1_out,
        "rev2_hash": rev2.config_hash,
        "rev2_result": rev2_out,
    }


def cmd_degraded(orch: EstateTourOrchestrator, _args: argparse.Namespace) -> dict[str, Any]:
    degraded_out = orch.run_sample_pool("degraded_listings_pool.json")
    empty_out = orch.sort_listings_pool(
        {"trace_req_id": "tour-empty-00", "now_ts": 1733400000, "slate_size": 5, "listings": [], "booked_listing_ids": []}
    )
    return {
        "mode": "degraded",
        "degraded_listings_result": degraded_out,
        "empty_slate_result": empty_out,
    }


def cmd_sort_listings(orch: EstateTourOrchestrator, args: argparse.Namespace) -> dict[str, Any]:
    doc = read_json_mapping(args.pool_file)
    return orch.sort_listings_pool(doc, strategy_id=args.strategy_id)


def cmd_bump_strategy(orch: EstateTourOrchestrator, args: argparse.Namespace) -> dict[str, Any]:
    patch = read_json_mapping(args.patch_file)
    bundle = orch.strategy_registry.bump_strategy(
        strategy_id=args.strategy_id,
        updates=patch,
        expected_revision=args.expected_revision,
        change_tag=args.tag,
    )
    return {"strategy_id": bundle.strategy_id, "revision_no": bundle.revision_no, "config_hash": bundle.config_hash}


def cmd_trace_report(orch: EstateTourOrchestrator, args: argparse.Namespace) -> dict[str, Any]:
    return {
        "revisions": [asdict(r) for r in orch.strategy_registry.list_revisions(args.strategy_id)],
        "traces": [asdict(t) for t in orch.trace_service.recent_traces(limit=args.limit)],
    }


def cmd_joint_batch(orch: EstateTourOrchestrator, args: argparse.Namespace) -> dict[str, Any]:
    doc = read_json_mapping(args.batch_file)
    listings = doc.get("listings", []) if args.listings_file is None else read_json_mapping(args.listings_file)["listings"]
    if args.preview:
        return orch.preview_joint_batch(doc, listings=list(listings), strategy_id=args.strategy_id)
    return orch.submit_joint_batch(
        doc,
        listings=list(listings),
        strategy_id=args.strategy_id,
        idempotency_key=args.idempotency_key,
    )


COMMAND_REGISTRY: dict[str, Callable[[EstateTourOrchestrator, argparse.Namespace], dict[str, Any]]] = {
    "demo": cmd_demo,
    "degraded": cmd_degraded,
    "sort-listings": cmd_sort_listings,
    "bump-strategy": cmd_bump_strategy,
    "trace-report": cmd_trace_report,
    "joint-batch": cmd_joint_batch,
}


def run_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="estate-tour-rank", description="Resale tour ranking CLI")
    parser.add_argument("--db", default=None)
    parser.add_argument("--snapshot", default=None)
    parser.add_argument("--strategy-file", default=None)
    sub = parser.add_subparsers(dest="subcommand", required=True)
    sub.add_parser("demo")
    sub.add_parser("degraded")

    p_sort = sub.add_parser("sort-listings")
    p_sort.add_argument("--pool-file", required=True)
    p_sort.add_argument("--strategy-id", default="urban_buyer_primary")

    p_bump = sub.add_parser("bump-strategy")
    p_bump.add_argument("--patch-file", required=True)
    p_bump.add_argument("--strategy-id", default="urban_buyer_primary")
    p_bump.add_argument("--expected-revision", type=int, required=True)
    p_bump.add_argument("--tag", default="cli_bump")

    p_tr = sub.add_parser("trace-report")
    p_tr.add_argument("--strategy-id", default="urban_buyer_primary")
    p_tr.add_argument("--limit", type=int, default=10)

    p_jb = sub.add_parser("joint-batch")
    p_jb.add_argument("--batch-file", required=True)
    p_jb.add_argument("--listings-file", default=None)
    p_jb.add_argument("--strategy-id", default="urban_buyer_primary")
    p_jb.add_argument("--idempotency-key", default=None)
    p_jb.add_argument("--preview", action="store_true")

    args = parser.parse_args(argv)
    orch, tmp_ctx = _create_temp_orchestrator(args.db, args.snapshot, args.strategy_file)
    try:
        handler = COMMAND_REGISTRY[args.subcommand]
        output = handler(orch, args)
        print(json.dumps(output, indent=2, ensure_ascii=False))
        return 0
    except EstateRankException as exc:
        print(json.dumps({"error": type(exc).__name__, "detail": str(exc)}, ensure_ascii=False))
        return 2
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    sys.exit(run_cli())
