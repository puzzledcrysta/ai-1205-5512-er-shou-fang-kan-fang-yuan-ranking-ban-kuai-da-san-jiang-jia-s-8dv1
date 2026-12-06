from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from estate_tour_rank import EstateTourOrchestrator, resolve_strategy_file
from estate_tour_rank.core.tour_persistence import (
    JointDispatchConflict,
    ListingPayloadError,
    OptimisticRevisionCollision,
)


DECLARED_ROUTES: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz"},
    {"method": "GET", "path": "/routes"},
    {"method": "POST", "path": "/api/v1/tours/sort"},
    {"method": "POST", "path": "/api/v1/tours/calibrate"},
    {"method": "POST", "path": "/api/v1/joint-tours/batches"},
    {"method": "POST", "path": "/api/v1/joint-tours/preview"},
    {"method": "GET", "path": "/api/v1/joint-tours/batches"},
    {"method": "GET", "path": "/api/v1/joint-tours/occupancy"},
    {"method": "GET", "path": "/api/v1/strategy/active"},
    {"method": "POST", "path": "/api/v1/strategy/bump"},
    {"method": "POST", "path": "/api/v1/strategy/rollback"},
    {"method": "GET", "path": "/api/v1/strategy/revisions"},
    {"method": "GET", "path": "/api/v1/traces/recent"},
]


class EstateHttpServer(ThreadingHTTPServer):
    def __init__(self, bind_addr: tuple[str, int], orchestrator: EstateTourOrchestrator) -> None:
        self.orchestrator = orchestrator
        super().__init__(bind_addr, EstateRequestHandler)


class EstateRequestHandler(BaseHTTPRequestHandler):
    server: EstateHttpServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _write_json(self, status_code: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _parse_body(self) -> dict[str, Any]:
        nbytes = int(self.headers.get("Content-Length", "0"))
        if nbytes <= 0:
            return {}
        data = json.loads(self.rfile.read(nbytes).decode("utf-8"))
        if not isinstance(data, dict):
            raise ListingPayloadError("Body must be a JSON object")
        return data

    def _route_request(self, method: str) -> None:
        parsed = urlsplit(self.path)
        segments = tuple(seg for seg in parsed.path.split("/") if seg)
        query = parse_qs(parsed.query)
        orch = self.server.orchestrator
        try:
            body = self._parse_body() if method == "POST" else {}
            match (method, segments):
                case ("GET", ("healthz",)):
                    self._write_json(
                        HTTPStatus.OK,
                        {"status": "ok", "service": "estate_tour_rank", "wal_status": orch.bridge.wal_status()},
                    )
                case ("GET", ("routes",)):
                    self._write_json(HTTPStatus.OK, {"routes": DECLARED_ROUTES})
                case ("POST", ("api", "v1", "tours", "sort")):
                    sid = str(body.get("strategy_id", "urban_buyer_primary"))
                    self._write_json(HTTPStatus.OK, orch.sort_listings_pool(body, strategy_id=sid))
                case ("POST", ("api", "v1", "tours", "calibrate")):
                    rep = orch.value_scorer.calibrate_tau(list(body.get("records", [])))
                    self._write_json(HTTPStatus.OK, {"calibration_report": asdict(rep)})
                case ("POST", ("api", "v1", "joint-tours", "batches")):
                    sid = str(body.get("strategy_id", "urban_buyer_primary"))
                    idem = body.get("idempotency_key")
                    payload = orch.submit_joint_batch(
                        batch_doc=body,
                        listings=list(body.get("listings", [])),
                        strategy_id=sid,
                        idempotency_key=None if idem is None else str(idem),
                    )
                    self._write_json(HTTPStatus.OK, payload)
                case ("POST", ("api", "v1", "joint-tours", "preview")):
                    sid = str(body.get("strategy_id", "urban_buyer_primary"))
                    payload = orch.preview_joint_batch(
                        batch_doc=body,
                        listings=list(body.get("listings", [])),
                        strategy_id=sid,
                    )
                    self._write_json(HTTPStatus.OK, payload)
                case ("GET", ("api", "v1", "joint-tours", "batches")):
                    limit = int(query.get("limit", ["20"])[0])
                    self._write_json(
                        HTTPStatus.OK,
                        {"batches": orch.joint_dispatch.list_dispatched_batches(limit=limit)},
                    )
                case ("GET", ("api", "v1", "joint-tours", "occupancy")):
                    self._write_json(
                        HTTPStatus.OK,
                        {"occupied_listing_ids": sorted(orch.joint_dispatch.occupied_listings())},
                    )
                case ("GET", ("api", "v1", "strategy", "active")):
                    sid = query.get("strategy_id", ["urban_buyer_primary"])[0]
                    bundle = orch.strategy_registry.current_strategy(sid)
                    self._write_json(HTTPStatus.OK, {"config_hash": bundle.config_hash, **bundle.as_payload()})
                case ("POST", ("api", "v1", "strategy", "bump")):
                    sid = str(body.get("strategy_id", "urban_buyer_primary"))
                    exp_rev = int(body["expected_revision"])
                    updates = dict(body.get("updates", {}))
                    tag = str(body.get("change_tag", "http_bump"))
                    bundle = orch.strategy_registry.bump_strategy(sid, updates, expected_revision=exp_rev, change_tag=tag)
                    self._write_json(HTTPStatus.OK, {"config_hash": bundle.config_hash, **bundle.as_payload()})
                case ("POST", ("api", "v1", "strategy", "rollback")):
                    sid = str(body.get("strategy_id", "urban_buyer_primary"))
                    tgt = int(body["target_revision"])
                    exp_cur = int(body["expected_current_revision"])
                    bundle = orch.strategy_registry.rollback_strategy(sid, tgt, expected_current_revision=exp_cur)
                    self._write_json(HTTPStatus.OK, {"config_hash": bundle.config_hash, **bundle.as_payload()})
                case ("GET", ("api", "v1", "strategy", "revisions")):
                    sid = query.get("strategy_id", ["urban_buyer_primary"])[0]
                    revs = [asdict(r) for r in orch.strategy_registry.list_revisions(sid)]
                    self._write_json(HTTPStatus.OK, {"strategy_id": sid, "revisions": revs})
                case ("GET", ("api", "v1", "traces", "recent")):
                    limit = int(query.get("limit", ["20"])[0])
                    traces = [asdict(t) for t in orch.trace_service.recent_traces(limit=limit)]
                    self._write_json(HTTPStatus.OK, {"traces": traces})
                case _:
                    self._write_json(HTTPStatus.NOT_FOUND, {"error": "not_found", "path": parsed.path})
        except OptimisticRevisionCollision as exc:
            self._write_json(HTTPStatus.CONFLICT, {"error": "revision_conflict", "detail": str(exc)})
        except JointDispatchConflict as exc:
            self._write_json(HTTPStatus.CONFLICT, {"error": "joint_dispatch_conflict", "detail": str(exc)})
        except (ListingPayloadError, ValueError, KeyError, json.JSONDecodeError) as exc:
            self._write_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_payload", "detail": str(exc)})

    def do_GET(self) -> None:
        self._route_request("GET")

    def do_POST(self) -> None:
        self._route_request("POST")


def make_estate_server(
    listen_host: str = "127.0.0.1",
    listen_port: int = 8000,
    db_file: Path | str | None = None,
    snapshot_file: Path | str | None = None,
    strategy_file: Path | str | None = None,
) -> EstateHttpServer:
    resolved_db = db_file or os.environ.get("ESTATE_TOUR_DB") or str(Path(tempfile.gettempdir()) / "estate_tour.db")
    resolved_snap = snapshot_file or os.environ.get("ESTATE_TOUR_SNAPSHOT") or str(
        Path(tempfile.gettempdir()) / "tour_strategy_snapshot.json"
    )
    orch = EstateTourOrchestrator(
        db_file=resolved_db,
        snapshot_file=resolved_snap,
        strategy_file=strategy_file or resolve_strategy_file(),
    )
    return EstateHttpServer((listen_host, listen_port), orch)


def run_server(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Estate tour rank HTTP server")
    parser.add_argument("--listen-host", default="127.0.0.1")
    parser.add_argument("--listen-port", type=int, default=8000)
    parser.add_argument("--db", default=None)
    parser.add_argument("--snapshot", default=None)
    args = parser.parse_args(argv)
    srv = make_estate_server(
        listen_host=args.listen_host,
        listen_port=args.listen_port,
        db_file=args.db,
        snapshot_file=args.snapshot,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    run_server()
