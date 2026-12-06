from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from estate_tour_rank.core.tour_persistence import ListingPayloadError
from estate_tour_rank.price_drop_freshness.contracts import FreshnessScoredListing

# Rejection reason vocabulary. The system, never the caller, decides batch boundaries.
REASON_INSUFFICIENT_CANDIDATES = "insufficient_candidates"
REASON_AGENT_OVERLOAD = "agent_overload"
REASON_COMPOUND_SPACING = "compound_spacing_violation"
REASON_SUBMARKET_QUOTA = "submarket_quota_violation"
REASON_CONTENTION_EXHAUSTED = "listing_contention_exhausted"
REASON_UNKNOWN_LISTING = "unknown_listing"

# Statuses reported for an individual buyer within a batch.
BUYER_DISPATCHED = "dispatched"
BUYER_DEFERRED = "deferred"

# Overall batch statuses.
BATCH_FULL = "fully_dispatched"
BATCH_PARTIAL = "partially_dispatched"
BATCH_EMPTY = "empty_batch"


@dataclass(frozen=True)
class BuyerRequirement:
    """One buyer's requested tour inside a joint batch."""

    buyer_id: str
    candidate_listing_ids: tuple[str, ...]
    slot_count: int
    max_per_agent: int
    compound_window_span: int
    max_per_compound: int
    submarket_caps: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_raw(cls, raw: dict[str, Any]) -> "BuyerRequirement":
        buyer_id = str(raw.get("buyer_id", "")).strip()
        if not buyer_id:
            raise ListingPayloadError("BuyerRequirement missing buyer_id")
        candidate_ids = [str(x).strip() for x in raw.get("candidate_listing_ids", []) if str(x).strip()]
        if not candidate_ids:
            raise ListingPayloadError(f"Buyer {buyer_id} requires at least one candidate_listing_id")
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ListingPayloadError(f"Buyer {buyer_id} declares duplicate candidate_listing_ids")
        slot_count = int(raw.get("slot_count", len(candidate_ids)))
        if slot_count <= 0:
            raise ListingPayloadError(f"Buyer {buyer_id} slot_count must be positive")
        if slot_count > len(candidate_ids):
            raise ListingPayloadError(
                f"Buyer {buyer_id} slot_count {slot_count} exceeds candidate pool {len(candidate_ids)}"
            )
        raw_caps = dict(raw.get("submarket_caps", {}))
        submarket_caps = {str(k).strip().lower(): max(0, int(v)) for k, v in raw_caps.items()}
        window_span = max(1, int(raw.get("compound_window_span", 3)))
        return cls(
            buyer_id=buyer_id,
            candidate_listing_ids=tuple(candidate_ids),
            slot_count=slot_count,
            max_per_agent=max(1, int(raw.get("max_per_agent", 2))),
            compound_window_span=window_span,
            max_per_compound=max(1, int(raw.get("max_per_compound", 1))),
            submarket_caps=submarket_caps,
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "buyer_id": self.buyer_id,
            "candidate_listing_ids": list(self.candidate_listing_ids),
            "slot_count": self.slot_count,
            "max_per_agent": self.max_per_agent,
            "compound_window_span": self.compound_window_span,
            "max_per_compound": self.max_per_compound,
            "submarket_caps": dict(sorted(self.submarket_caps.items())),
        }

    def canonical_payload(self) -> dict[str, Any]:
        """Order-independent form used for idempotency hashing and replay detection."""
        payload = self.to_payload()
        payload["candidate_listing_ids"] = sorted(self.candidate_listing_ids)
        return payload


@dataclass(frozen=True)
class JointBatchRequest:
    """A whole batch of concurrent buyer requests; one submission = one adjudicated batch."""

    batch_ref: str
    now_ts: int
    buyers: tuple[BuyerRequirement, ...]

    @classmethod
    def from_raw(cls, raw: dict[str, Any]) -> "JointBatchRequest":
        batch_ref = str(raw.get("batch_ref", "")).strip()
        if not batch_ref:
            raise ListingPayloadError("JointBatchRequest missing batch_ref")
        raw_buyers = list(raw.get("buyers", []))
        if not raw_buyers:
            raise ListingPayloadError(f"Batch {batch_ref} contains no buyers")
        buyers = tuple(BuyerRequirement.from_raw(item) for item in raw_buyers)
        buyer_ids = [b.buyer_id for b in buyers]
        if len(set(buyer_ids)) != len(buyer_ids):
            raise ListingPayloadError(f"Batch {batch_ref} contains duplicate buyer_id values")
        now_ts = int(raw.get("now_ts", 0))
        return cls(batch_ref=batch_ref, now_ts=now_ts, buyers=buyers)

    def canonical_payload(self) -> dict[str, Any]:
        """Deterministic, order-independent canonical form used for idempotency adjudication."""
        return {
            "batch_ref": self.batch_ref,
            "now_ts": self.now_ts,
            "buyers": sorted((b.canonical_payload() for b in self.buyers), key=lambda doc: doc["buyer_id"]),
        }


@dataclass(frozen=True)
class BuyerRejection:
    """Why a buyer could not be finalized in this batch."""

    buyer_id: str
    reason_code: str
    detail: str
    offender_listing_ids: tuple[str, ...] = ()

    def to_payload(self) -> dict[str, Any]:
        return {
            "buyer_id": self.buyer_id,
            "reason_code": self.reason_code,
            "detail": self.detail,
            "offender_listing_ids": list(self.offender_listing_ids),
        }


@dataclass(frozen=True)
class DispatchedItinerary:
    """A fully satisfied, hard-constraint-checked buyer itinerary."""

    buyer_id: str
    status: str
    slot_count: int
    listing_ids: tuple[str, ...]
    compounds: tuple[str, ...]
    submarkets: tuple[str, ...]
    agents: tuple[str, ...]
    agent_counts: dict[str, int]
    submarket_counts: dict[str, int]
    tour_scores: tuple[float, ...]

    def to_payload(self) -> dict[str, Any]:
        return {
            "buyer_id": self.buyer_id,
            "status": self.status,
            "slot_count": self.slot_count,
            "listing_ids": list(self.listing_ids),
            "compounds": list(self.compounds),
            "submarkets": list(self.submarkets),
            "agents": list(self.agents),
            "agent_counts": dict(sorted(self.agent_counts.items())),
            "submarket_counts": dict(sorted(self.submarket_counts.items())),
            "tour_scores": list(self.tour_scores),
        }


@dataclass(frozen=True)
class JointBatchResult:
    """The dispatchable artifact produced by one batch adjudication."""

    dispatch_id: str
    batch_ref: str
    batch_status: str
    strategy_id: str
    revision_no: int
    config_hash: str
    dispatched: list[DispatchedItinerary]
    rejections: list[BuyerRejection]
    occupied_listing_ids: tuple[str, ...]
    total_buyers: int
    dispatched_buyer_count: int
    replayed: bool = False

    def to_payload(self) -> dict[str, Any]:
        return {
            "dispatch_id": self.dispatch_id,
            "batch_ref": self.batch_ref,
            "batch_status": self.batch_status,
            "strategy_id": self.strategy_id,
            "revision_no": self.revision_no,
            "config_hash": self.config_hash,
            "replayed": self.replayed,
            "total_buyers": self.total_buyers,
            "dispatched_buyer_count": self.dispatched_buyer_count,
            "dispatched_itineraries": [item.to_payload() for item in self.dispatched],
            "rejections": [item.to_payload() for item in self.rejections],
            "occupied_listing_ids": list(self.occupied_listing_ids),
        }


# Internal engine record carrying the scored candidate pool for one batch.
@dataclass(frozen=True)
class ScoredBuyerPool:
    buyer: BuyerRequirement
    candidates: tuple[FreshnessScoredListing, ...]
    unknown_ids: tuple[str, ...]
    pre_occupied_ids: tuple[str, ...]
