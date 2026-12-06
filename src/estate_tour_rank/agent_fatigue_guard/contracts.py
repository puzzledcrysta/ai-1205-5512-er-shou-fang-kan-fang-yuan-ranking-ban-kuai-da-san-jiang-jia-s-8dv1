from __future__ import annotations

from dataclasses import dataclass, field

from estate_tour_rank.compound_dedup_win.contracts import DedupWindowSlot


@dataclass(frozen=True)
class AgentExposureStats:
    agent_id: str
    listing_count: int
    share_of_slate: float
    penalized_slots: int


@dataclass(frozen=True)
class GuardedTourSlot:
    final_rank: int
    dedup_slot: DedupWindowSlot
    agent_exposure_index: int
    fatigue_multiplier: float
    final_tour_score: float
    fatigue_penalized: bool
    consecutive_repeat: bool = False


@dataclass(frozen=True)
class AgentFatigueReport:
    final_slate: list[GuardedTourSlot]
    agent_counts: dict[str, int] = field(default_factory=dict)
    penalized_count: int = 0
    concentration_hhi: float = 0.0
    agent_stats: list[AgentExposureStats] = field(default_factory=list)
    config_hash: str = ""
