from __future__ import annotations

from dataclasses import dataclass, field

from estate_tour_rank.compound_dedup_win.contracts import DedupWindowSlot


@dataclass(frozen=True)
class SubmarketAllocation:
    submarket: str
    share_input: float
    exact_units: str
    allocated_units: int


@dataclass(frozen=True)
class SubmarketCapPlan:
    slate_size: int
    allocated_total: int
    strictly_conserved: bool
    allocations: dict[str, SubmarketAllocation]
    config_hash: str


@dataclass(frozen=True)
class DistrictMixResult:
    mixed_slots: list[DedupWindowSlot]
    cap_plan: SubmarketCapPlan
    submarket_counts: dict[str, int] = field(default_factory=dict)
    backfill_moves: int = 0
