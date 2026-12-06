from __future__ import annotations

from estate_tour_rank.listing_value_scorer.contracts import ValuedListing
from estate_tour_rank.price_drop_freshness.contracts import (
    DropWindowSpec,
    DropWindowSummary,
    FreshnessScoredListing,
)
from estate_tour_rank.price_drop_freshness.drop_decay_engine import DropDecayEngine
from estate_tour_rank.tour_strategy_registry.contracts import DropFreshnessConfig, TourStrategyBundle


class PriceDropFreshnessService:
    """Public service for price-drop half-open freshness window evaluation."""

    def __init__(self) -> None:
        self._engine = DropDecayEngine()

    def apply_freshness_decay(
        self,
        valued_listings: list[ValuedListing],
        now_ts: int,
        strategy: TourStrategyBundle | None = None,
    ) -> list[FreshnessScoredListing]:
        cfg = strategy.drop_freshness if strategy is not None else DropFreshnessConfig(5.0, 0.38, 0.02)
        return [self._engine.evaluate(item, now_ts=now_ts, cfg=cfg) for item in valued_listings]

    def bucket_ages(self, age_days_list: list[float]) -> dict[str, int]:
        counts = {"fresh_24h": 0, "recent_72h": 0, "mid_week": 0, "aging": 0, "invalid": 0}
        for val in age_days_list:
            b = self._engine.bucket_drop_age(val)
            counts[b] += 1
        return counts

    def summarize_freshness(self, results: list[FreshnessScoredListing]) -> DropWindowSummary:
        return self._engine.summarize_results(results)

    def check_window_overlap(self, first: DropWindowSpec, second: DropWindowSpec) -> bool:
        return first.overlaps_half_open(second)
