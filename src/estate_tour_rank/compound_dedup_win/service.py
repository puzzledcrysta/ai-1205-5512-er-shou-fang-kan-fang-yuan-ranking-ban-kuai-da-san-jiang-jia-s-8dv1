from __future__ import annotations

from estate_tour_rank.compound_dedup_win.compound_window import CompoundWindowEngine
from estate_tour_rank.compound_dedup_win.contracts import CompoundDedupOutput
from estate_tour_rank.price_drop_freshness.contracts import FreshnessScoredListing
from estate_tour_rank.tour_strategy_registry.contracts import CompoundDedupConfig, TourStrategyBundle


class CompoundDedupWinService:
    """Public service for residential compound sliding-window deduplication."""

    def __init__(self) -> None:
        self._engine = CompoundWindowEngine()

    @property
    def cache_resets(self) -> int:
        return self._engine.cache_resets

    @property
    def cached_hash(self) -> str:
        return self._engine._cached_hash

    def on_strategy_invalidated(self, new_hash: str) -> None:
        self._engine.drop_cache(new_hash)

    def deduplicate_listings(
        self,
        fresh_listings: list[FreshnessScoredListing],
        strategy: TourStrategyBundle | None = None,
        limit: int | None = None,
    ) -> CompoundDedupOutput:
        if strategy is not None:
            cfg = strategy.compound_dedup
            cfg_hash = strategy.config_hash
        else:
            cfg = CompoundDedupConfig(3, 1, dict(CompoundWindowEngine.BASE_PRIORITIES))
            cfg_hash = "default"
        return self._engine.deduplicate(fresh_listings, cfg=cfg, config_hash=cfg_hash, limit=limit)
