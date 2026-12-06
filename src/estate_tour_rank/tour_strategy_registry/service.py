from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from estate_tour_rank.core.tour_persistence import TourSqliteBridge, read_json_mapping
from estate_tour_rank.tour_strategy_registry.contracts import StrategyRevisionEntry, TourStrategyBundle
from estate_tour_rank.tour_strategy_registry.strategy_vault import TourStrategyVault


class TourStrategyRegistryService:
    """Public service for versioned estate tour strategies and downstream cache invalidation."""

    def __init__(self, bridge: TourSqliteBridge, snapshot_path: Path | str) -> None:
        self._vault = TourStrategyVault(bridge=bridge, snapshot_path=snapshot_path)
        self._observers: list[Callable[[str], None]] = []

    def subscribe_invalidation(self, callback: Callable[[str], None]) -> None:
        self._observers.append(callback)

    def _emit_hash_invalidation(self, config_hash: str) -> None:
        for fn in self._observers:
            fn(config_hash)

    def bootstrap_file(self, config_file: Path | str) -> TourStrategyBundle:
        raw = read_json_mapping(config_file)
        bundle = self._vault.seed_if_missing(raw, tag="bootstrap_json")
        self._emit_hash_invalidation(bundle.config_hash)
        return bundle

    def bootstrap_dict(self, raw_defaults: dict[str, Any]) -> TourStrategyBundle:
        bundle = self._vault.seed_if_missing(raw_defaults, tag="bootstrap_dict")
        self._emit_hash_invalidation(bundle.config_hash)
        return bundle

    def bump_strategy(
        self,
        strategy_id: str,
        updates: dict[str, Any],
        expected_revision: int,
        change_tag: str = "strategy_bump",
        ts_override: int | None = None,
    ) -> TourStrategyBundle:
        bundle = self._vault.publish_revision(
            strategy_id=strategy_id,
            updates=updates,
            expected_revision=expected_revision,
            change_tag=change_tag,
            ts_override=ts_override,
        )
        self._emit_hash_invalidation(bundle.config_hash)
        return bundle

    def rollback_strategy(
        self,
        strategy_id: str,
        target_revision: int,
        expected_current_revision: int,
    ) -> TourStrategyBundle:
        bundle = self._vault.rollback_to_revision(
            strategy_id=strategy_id,
            target_revision=target_revision,
            expected_current_revision=expected_current_revision,
        )
        self._emit_hash_invalidation(bundle.config_hash)
        return bundle

    def current_strategy(self, strategy_id: str = "urban_buyer_primary") -> TourStrategyBundle:
        return self._vault.load_active(strategy_id)

    def list_revisions(self, strategy_id: str = "urban_buyer_primary") -> list[StrategyRevisionEntry]:
        return self._vault.history(strategy_id)
