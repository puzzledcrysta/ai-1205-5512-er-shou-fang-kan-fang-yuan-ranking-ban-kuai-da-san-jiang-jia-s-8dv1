from __future__ import annotations

from estate_tour_rank.agent_fatigue_guard.contracts import (
    AgentExposureStats,
    AgentFatigueReport,
    GuardedTourSlot,
)
from estate_tour_rank.compound_dedup_win.contracts import DedupWindowSlot
from estate_tour_rank.tour_strategy_registry.contracts import AgentFatigueConfig


class BrokerExposureController:
    """Per-broker viewing exposure fatigue decay with hash-invalidated decay cache."""

    def __init__(self) -> None:
        self._cached_hash: str = ""
        self._decay_lut: dict[int, float] = {}
        self.cache_resets: int = 0

    def sync_cache(self, config_hash: str, cfg: AgentFatigueConfig) -> None:
        if self._cached_hash == config_hash and self._decay_lut:
            return
        self._decay_lut.clear()
        for excess in range(0, 16):
            self._decay_lut[excess] = round(max(0.15, (1.0 - cfg.fatigue_decay_rate) ** excess), 6)
        self._cached_hash = config_hash
        self.cache_resets += 1

    def drop_cache(self, new_hash: str) -> None:
        if new_hash != self._cached_hash:
            self._decay_lut.clear()
            self._cached_hash = ""
            self.cache_resets += 1

    @staticmethod
    def build_agent_stats(selected: list[GuardedTourSlot], agent_counts: dict[str, int]) -> tuple[list[AgentExposureStats], float]:
        total = len(selected)
        if total == 0:
            return [], 0.0
        penalized_by_agent: dict[str, int] = {}
        for slot in selected:
            if slot.fatigue_penalized:
                aid = slot.dedup_slot.fresh_listing.valued.listing.agent_id
                penalized_by_agent[aid] = penalized_by_agent.get(aid, 0) + 1
        stats: list[AgentExposureStats] = []
        hhi = 0.0
        for aid in sorted(agent_counts.keys()):
            cnt = agent_counts[aid]
            share = cnt / total
            hhi += share * share
            stats.append(
                AgentExposureStats(
                    agent_id=aid,
                    listing_count=cnt,
                    share_of_slate=round(share, 6),
                    penalized_slots=penalized_by_agent.get(aid, 0),
                )
            )
        return stats, round(hhi, 6)

    def guard_slate(
        self,
        mixed_slots: list[DedupWindowSlot],
        cfg: AgentFatigueConfig,
        config_hash: str,
    ) -> AgentFatigueReport:
        self.sync_cache(config_hash=config_hash, cfg=cfg)
        pool = list(mixed_slots)
        selected: list[GuardedTourSlot] = []
        agent_counts: dict[str, int] = {}
        penalized_total = 0
        last_agent = ""

        for rank in range(1, len(pool) + 1):
            best_idx = 0
            best_key: tuple[float, str] | None = None
            best_score = 0.0
            best_mult = 1.0
            best_exp = 1
            best_pen = False
            best_consec = False

            for idx, slot in enumerate(pool):
                lst = slot.fresh_listing.valued.listing
                seen = agent_counts.get(lst.agent_id, 0)
                exp_idx = seen + 1
                over_cap = max(0, exp_idx - cfg.max_listings_per_agent)
                mult = self._decay_lut.get(over_cap, (1.0 - cfg.fatigue_decay_rate) ** over_cap) if over_cap > 0 else 1.0
                consec = bool(last_agent and lst.agent_id == last_agent and cfg.fatigue_decay_rate > 0.0)
                if consec and over_cap == 0:
                    mult *= max(0.80, 1.0 - 0.15 * cfg.fatigue_decay_rate)
                final_sc = round(slot.dedup_adjusted_score * mult, 6)
                key = (-final_sc, lst.listing_id)
                if best_key is None or key < best_key:
                    best_key = key
                    best_idx = idx
                    best_score = final_sc
                    best_mult = round(mult, 6)
                    best_exp = exp_idx
                    best_pen = over_cap > 0
                    best_consec = consec

            chosen = pool.pop(best_idx)
            aid = chosen.fresh_listing.valued.listing.agent_id
            agent_counts[aid] = agent_counts.get(aid, 0) + 1
            last_agent = aid
            if best_pen:
                penalized_total += 1
            selected.append(
                GuardedTourSlot(
                    final_rank=rank,
                    dedup_slot=chosen,
                    agent_exposure_index=best_exp,
                    fatigue_multiplier=best_mult,
                    final_tour_score=best_score,
                    fatigue_penalized=best_pen,
                    consecutive_repeat=best_consec,
                )
            )

        stats, hhi = self.build_agent_stats(selected, agent_counts)
        return AgentFatigueReport(
            final_slate=selected,
            agent_counts=agent_counts,
            penalized_count=penalized_total,
            concentration_hhi=hhi,
            agent_stats=stats,
            config_hash=config_hash,
        )
