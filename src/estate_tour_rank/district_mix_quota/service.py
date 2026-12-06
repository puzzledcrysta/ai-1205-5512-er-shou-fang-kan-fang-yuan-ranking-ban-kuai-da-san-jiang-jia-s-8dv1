from __future__ import annotations

from estate_tour_rank.compound_dedup_win.contracts import DedupWindowSlot
from estate_tour_rank.district_mix_quota.contracts import DistrictMixResult, SubmarketCapPlan
from estate_tour_rank.district_mix_quota.submarket_quota import SubmarketQuotaAllocator
from estate_tour_rank.tour_strategy_registry.contracts import DistrictQuotaConfig, TourStrategyBundle


class DistrictMixQuotaService:
    """Public service for school-district and submarket quota mixing."""

    def __init__(self) -> None:
        self._allocator = SubmarketQuotaAllocator()

    @property
    def cache_resets(self) -> int:
        return self._allocator.cache_resets

    @property
    def cached_hash(self) -> str:
        return self._allocator._cache_key[0] if self._allocator._cache_key else ""

    def on_strategy_invalidated(self, new_hash: str) -> None:
        self._allocator.invalidate_cache(new_hash)

    def compute_submarket_caps(
        self,
        slate_size: int,
        submarket_shares: dict[str, float],
        config_hash: str = "adhoc",
    ) -> SubmarketCapPlan:
        return self._allocator.build_conserved_plan(
            slate_size=slate_size,
            submarket_shares=submarket_shares,
            config_hash=config_hash,
        )

    def enforce_district_mix(
        self,
        slots: list[DedupWindowSlot],
        strategy: TourStrategyBundle | None = None,
        target_slate: int | None = None,
    ) -> DistrictMixResult:
        if strategy is not None:
            cfg = strategy.district_quota
            cfg_hash = strategy.config_hash
        else:
            cfg = DistrictQuotaConfig(
                slate_size=8,
                submarket_shares={"core_school": 0.40, "metro_commute": 0.35, "riverside_new": 0.25},
            )
            cfg_hash = "default"
        return self._allocator.mix_slots(
            slots=slots,
            cfg=cfg,
            config_hash=cfg_hash,
            target_slate=target_slate,
        )
