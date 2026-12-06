from __future__ import annotations

from dataclasses import replace
from decimal import Decimal, ROUND_DOWN

from estate_tour_rank.compound_dedup_win.contracts import DedupWindowSlot
from estate_tour_rank.district_mix_quota.contracts import (
    DistrictMixResult,
    SubmarketAllocation,
    SubmarketCapPlan,
)
from estate_tour_rank.tour_strategy_registry.contracts import DistrictQuotaConfig


class SubmarketQuotaAllocator:
    """Largest-remainder submarket quota conservation allocator with hash-invalidated cache."""

    def __init__(self) -> None:
        self._cache_key: tuple[str, int] | None = None
        self._cached_plan: SubmarketCapPlan | None = None
        self.cache_resets: int = 0

    def invalidate_cache(self, new_hash: str) -> None:
        if self._cache_key is None or self._cache_key[0] != new_hash:
            self._cached_plan = None
            self._cache_key = None
            self.cache_resets += 1

    @staticmethod
    def build_conserved_plan(
        slate_size: int,
        submarket_shares: dict[str, float],
        config_hash: str,
    ) -> SubmarketCapPlan:
        n_slots = max(0, int(slate_size))
        active_shares = {k: Decimal(str(max(0.0, v))) for k, v in sorted(submarket_shares.items()) if v > 0.0}
        if n_slots == 0 or not active_shares:
            zero_allocs = {
                k: SubmarketAllocation(k, float(v), "0.0000", 0)
                for k, v in sorted(submarket_shares.items())
            }
            return SubmarketCapPlan(
                slate_size=n_slots,
                allocated_total=0,
                strictly_conserved=(n_slots == 0),
                allocations=zero_allocs,
                config_hash=config_hash,
            )

        total_weight = sum(active_shares.values(), Decimal("0"))
        exacts: dict[str, Decimal] = {}
        floors: dict[str, int] = {}
        remainders: dict[str, Decimal] = {}

        for sub, w_dec in active_shares.items():
            exact = (Decimal(n_slots) * w_dec) / total_weight
            fl = int(exact.quantize(Decimal("1"), rounding=ROUND_DOWN))
            exacts[sub] = exact
            floors[sub] = fl
            remainders[sub] = exact - Decimal(fl)

        deficit = n_slots - sum(floors.values())
        order = sorted(active_shares.keys(), key=lambda s: (-remainders[s], -active_shares[s], s))
        for step in range(deficit):
            floors[order[step % len(order)]] += 1

        allocations: dict[str, SubmarketAllocation] = {}
        for sub in sorted(submarket_shares.keys()):
            if sub in active_shares:
                allocations[sub] = SubmarketAllocation(
                    submarket=sub,
                    share_input=float(active_shares[sub]),
                    exact_units=str(exacts[sub].quantize(Decimal("0.0001"))),
                    allocated_units=floors[sub],
                )
            else:
                allocations[sub] = SubmarketAllocation(sub, 0.0, "0.0000", 0)

        allocated_sum = sum(a.allocated_units for a in allocations.values())
        return SubmarketCapPlan(
            slate_size=n_slots,
            allocated_total=allocated_sum,
            strictly_conserved=(allocated_sum == n_slots),
            allocations=allocations,
            config_hash=config_hash,
        )

    def get_plan(self, cfg: DistrictQuotaConfig, target_slate: int | None, config_hash: str) -> SubmarketCapPlan:
        size = cfg.slate_size if target_slate is None else max(0, int(target_slate))
        key = (config_hash, size)
        if self._cache_key == key and self._cached_plan is not None:
            return self._cached_plan
        plan = self.build_conserved_plan(size, cfg.submarket_shares, config_hash)
        self._cache_key = key
        self._cached_plan = plan
        self.cache_resets += 1
        return plan

    def mix_slots(
        self,
        slots: list[DedupWindowSlot],
        cfg: DistrictQuotaConfig,
        config_hash: str,
        target_slate: int | None = None,
    ) -> DistrictMixResult:
        requested = len(slots) if target_slate is None else min(len(slots), max(0, int(target_slate)))
        plan = self.get_plan(cfg, requested, config_hash)
        primary: list[DedupWindowSlot] = []
        overflow: list[DedupWindowSlot] = []
        counts: dict[str, int] = {}

        for slot in slots:
            if len(primary) >= requested:
                break
            sub = slot.fresh_listing.valued.listing.submarket
            cap = plan.allocations[sub].allocated_units if sub in plan.allocations else requested
            cur = counts.get(sub, 0)
            if cur < cap:
                primary.append(slot)
                counts[sub] = cur + 1
            else:
                overflow.append(slot)

        backfills = 0
        for slot in overflow:
            if len(primary) >= requested:
                break
            sub = slot.fresh_listing.valued.listing.submarket
            primary.append(slot)
            counts[sub] = counts.get(sub, 0) + 1
            backfills += 1

        renumbered = [replace(item, position=idx + 1) for idx, item in enumerate(primary)]
        return DistrictMixResult(
            mixed_slots=renumbered,
            cap_plan=plan,
            submarket_counts=counts,
            backfill_moves=backfills,
        )
