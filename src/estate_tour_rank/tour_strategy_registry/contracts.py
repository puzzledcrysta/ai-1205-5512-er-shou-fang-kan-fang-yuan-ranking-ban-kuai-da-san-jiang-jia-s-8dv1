from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DropFreshnessConfig:
    half_life_days: float
    urgent_drop_boost: float
    min_drop_pct: float

    @classmethod
    def from_obj(cls, raw: dict[str, Any]) -> "DropFreshnessConfig":
        return cls(
            half_life_days=max(0.25, float(raw.get("half_life_days", 5.0))),
            urgent_drop_boost=float(raw.get("urgent_drop_boost", 0.38)),
            min_drop_pct=max(0.0, float(raw.get("min_drop_pct", 0.02))),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "half_life_days": self.half_life_days,
            "urgent_drop_boost": self.urgent_drop_boost,
            "min_drop_pct": self.min_drop_pct,
        }


@dataclass(frozen=True)
class CompoundDedupConfig:
    window_span: int
    max_per_compound: int
    constraint_priorities: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_obj(cls, raw: dict[str, Any]) -> "CompoundDedupConfig":
        prios = {str(k): int(v) for k, v in dict(raw.get("constraint_priorities", {})).items()}
        return cls(
            window_span=max(1, int(raw.get("window_span", 3))),
            max_per_compound=max(1, int(raw.get("max_per_compound", 1))),
            constraint_priorities=prios,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_span": self.window_span,
            "max_per_compound": self.max_per_compound,
            "constraint_priorities": dict(sorted(self.constraint_priorities.items())),
        }


@dataclass(frozen=True)
class DistrictQuotaConfig:
    slate_size: int
    submarket_shares: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_obj(cls, raw: dict[str, Any]) -> "DistrictQuotaConfig":
        shares = {str(k): max(0.0, float(v)) for k, v in dict(raw.get("submarket_shares", {})).items()}
        return cls(
            slate_size=max(0, int(raw.get("slate_size", 8))),
            submarket_shares=shares,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "slate_size": self.slate_size,
            "submarket_shares": dict(sorted(self.submarket_shares.items())),
        }


@dataclass(frozen=True)
class AgentFatigueConfig:
    max_listings_per_agent: int
    fatigue_decay_rate: float

    @classmethod
    def from_obj(cls, raw: dict[str, Any]) -> "AgentFatigueConfig":
        return cls(
            max_listings_per_agent=max(1, int(raw.get("max_listings_per_agent", 2))),
            fatigue_decay_rate=min(0.95, max(0.0, float(raw.get("fatigue_decay_rate", 0.30)))),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_listings_per_agent": self.max_listings_per_agent,
            "fatigue_decay_rate": self.fatigue_decay_rate,
        }


@dataclass(frozen=True)
class TourStrategyBundle:
    strategy_id: str
    revision_no: int
    config_hash: str
    model_weights: dict[str, float]
    ips_min_propensity: float
    calibration_tau: float
    ood_energy_limit: float
    min_deal_prob_floor: float
    drop_freshness: DropFreshnessConfig
    compound_dedup: CompoundDedupConfig
    district_quota: DistrictQuotaConfig
    agent_fatigue: AgentFatigueConfig

    def as_payload(self) -> dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "revision_no": self.revision_no,
            "model_weights": dict(sorted(self.model_weights.items())),
            "ips_min_propensity": self.ips_min_propensity,
            "calibration_tau": self.calibration_tau,
            "ood_energy_limit": self.ood_energy_limit,
            "min_deal_prob_floor": self.min_deal_prob_floor,
            "drop_freshness": self.drop_freshness.to_dict(),
            "compound_dedup": self.compound_dedup.to_dict(),
            "district_quota": self.district_quota.to_dict(),
            "agent_fatigue": self.agent_fatigue.to_dict(),
        }


@dataclass(frozen=True)
class StrategyRevisionEntry:
    strategy_id: str
    revision_no: int
    config_hash: str
    change_tag: str
    is_current: bool
    updated_ts: int
