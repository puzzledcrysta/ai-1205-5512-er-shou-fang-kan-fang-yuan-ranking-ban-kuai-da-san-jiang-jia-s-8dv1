from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from estate_tour_rank.core.tour_persistence import ListingPayloadError


@dataclass(frozen=True)
class ListingCandidate:
    listing_id: str
    compound_id: str
    submarket: str
    agent_id: str
    floor_band: str
    verified: bool
    drop_ts: int
    drop_expiry_ts: int
    price_drop_pct: float
    click_pos: int
    historical_tour_ctr: float
    school_district_score: float
    price_per_sqm_edge: float
    layout_fit: float
    transit_access: float
    commute_km: float

    @classmethod
    def from_raw(cls, raw: dict[str, Any]) -> "ListingCandidate":
        lid = str(raw.get("listing_id", "")).strip()
        if not lid:
            raise ListingPayloadError("ListingCandidate missing listing_id")
        num_fields = {
            "price_drop_pct": float(raw.get("price_drop_pct", 0.0)),
            "historical_tour_ctr": float(raw.get("historical_tour_ctr", 0.0)),
            "school_district_score": float(raw.get("school_district_score", 0.0)),
            "price_per_sqm_edge": float(raw.get("price_per_sqm_edge", 0.0)),
            "layout_fit": float(raw.get("layout_fit", 0.0)),
            "transit_access": float(raw.get("transit_access", 0.0)),
            "commute_km": float(raw.get("commute_km", 0.0)),
        }
        for name, val in num_fields.items():
            if not math.isfinite(val):
                raise ListingPayloadError(f"Non-finite value for {name} in listing {lid}")
        return cls(
            listing_id=lid,
            compound_id=str(raw.get("compound_id", "cmp_unknown")).strip().lower(),
            submarket=str(raw.get("submarket", "metro_commute")).strip().lower(),
            agent_id=str(raw.get("agent_id", "ag_unknown")).strip().lower(),
            floor_band=str(raw.get("floor_band", "mid")).strip().lower(),
            verified=bool(raw.get("verified", True)),
            drop_ts=int(raw.get("drop_ts", 0)),
            drop_expiry_ts=int(raw.get("drop_expiry_ts", 0)),
            price_drop_pct=max(0.0, num_fields["price_drop_pct"]),
            click_pos=max(1, int(raw.get("click_pos", 1))),
            historical_tour_ctr=num_fields["historical_tour_ctr"],
            school_district_score=num_fields["school_district_score"],
            price_per_sqm_edge=num_fields["price_per_sqm_edge"],
            layout_fit=num_fields["layout_fit"],
            transit_access=num_fields["transit_access"],
            commute_km=max(0.0, num_fields["commute_km"]),
        )


@dataclass(frozen=True)
class ValuedListing:
    listing: ListingCandidate
    ips_multiplier: float
    debiased_ctr: float
    raw_score: float
    deal_probability: float
    energy_score: float
    ood_flagged: bool
    fallback_tag: str
    signals: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class TourCalibReport:
    optimal_tau: float
    ece_before: float
    ece_after: float
    record_count: int
