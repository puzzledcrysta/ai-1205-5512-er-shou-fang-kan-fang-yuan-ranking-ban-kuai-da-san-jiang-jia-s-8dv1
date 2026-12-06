from __future__ import annotations

from dataclasses import dataclass, field

from estate_tour_rank.price_drop_freshness.contracts import FreshnessScoredListing


@dataclass(frozen=True)
class CompoundConflictNote:
    listing_id: str
    triggered_constraints: tuple[str, ...]
    dominant_constraint: str
    dominant_priority: int


@dataclass(frozen=True)
class DedupWindowSlot:
    position: int
    fresh_listing: FreshnessScoredListing
    dedup_adjusted_score: float
    compound_hits_in_window: int
    suppressed_by_dedup: bool
    conflict_note: CompoundConflictNote | None = None


@dataclass(frozen=True)
class CompoundDedupOutput:
    admitted_slots: list[DedupWindowSlot]
    vetoed_listings: list[FreshnessScoredListing]
    conflict_notes: list[CompoundConflictNote] = field(default_factory=list)
    config_hash: str = ""
