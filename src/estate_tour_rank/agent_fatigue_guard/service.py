from __future__ import annotations

from estate_tour_rank.agent_fatigue_guard.broker_exposure import BrokerExposureController
from estate_tour_rank.agent_fatigue_guard.contracts import AgentExposureStats, AgentFatigueReport
from estate_tour_rank.compound_dedup_win.contracts import DedupWindowSlot
from estate_tour_rank.tour_strategy_registry.contracts import AgentFatigueConfig, TourStrategyBundle


class AgentFatigueGuardService:
    """Public service for controlling per-broker over-exposure across tour slates."""

    def __init__(self) -> None:
        self._controller = BrokerExposureController()

    @property
    def cache_resets(self) -> int:
        return self._controller.cache_resets

    @property
    def cached_hash(self) -> str:
        return self._controller._cached_hash

    def on_strategy_invalidated(self, new_hash: str) -> None:
        self._controller.drop_cache(new_hash)

    def apply_fatigue_guard(
        self,
        mixed_slots: list[DedupWindowSlot],
        strategy: TourStrategyBundle | None = None,
    ) -> AgentFatigueReport:
        if strategy is not None:
            cfg = strategy.agent_fatigue
            cfg_hash = strategy.config_hash
        else:
            cfg = AgentFatigueConfig(max_listings_per_agent=2, fatigue_decay_rate=0.30)
            cfg_hash = "default"
        return self._controller.guard_slate(mixed_slots=mixed_slots, cfg=cfg, config_hash=cfg_hash)

    def summarize_broker_concentration(self, report: AgentFatigueReport) -> tuple[list[AgentExposureStats], float]:
        return report.agent_stats, report.concentration_hhi
