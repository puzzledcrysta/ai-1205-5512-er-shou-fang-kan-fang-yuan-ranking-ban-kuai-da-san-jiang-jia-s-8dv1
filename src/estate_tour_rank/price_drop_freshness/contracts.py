from __future__ import annotations

from dataclasses import dataclass, field

from estate_tour_rank.listing_value_scorer.contracts import ValuedListing


@dataclass(frozen=True)
class DropWindowSpec:
    drop_ts: int
    expiry_ts: int

    def is_active_at(self, now_ts: int) -> bool:
        return self.drop_ts > 0 and self.expiry_ts > self.drop_ts and (self.drop_ts <= now_ts < self.expiry_ts)

    def overlaps_half_open(self, other: "DropWindowSpec") -> bool:
        return self.drop_ts < other.expiry_ts and other.drop_ts < self.expiry_ts


@dataclass(frozen=True)
class FreshnessScoredListing:
    valued: ValuedListing
    active_price_drop: bool
    drop_age_days: float
    freshness_multiplier: float
    freshness_score: float
    drop_status: str
    urgency_tier: str = "baseline"


@dataclass(frozen=True)
class DropWindowSummary:
    total_evaluated: int
    active_drop_count: int
    expired_drop_count: int
    mean_active_age_days: float
    bucket_histogram: dict[str, int] = field(default_factory=dict)
    tier_counts: dict[str, int] = field(default_factory=dict)
