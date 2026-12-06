from __future__ import annotations

from typing import Any

from estate_tour_rank.listing_value_scorer.contracts import (
    ListingCandidate,
    TourCalibReport,
    ValuedListing,
)
from estate_tour_rank.listing_value_scorer.deal_prob_model import (
    DealProbabilityModel,
    decimal_logsumexp_softmax,
    logsumexp_softmax,
)
from estate_tour_rank.tour_strategy_registry.contracts import TourStrategyBundle


class ListingValueScorerService:
    """Public service for scoring resale listings, IPS debiasing, and calibration."""

    def __init__(self) -> None:
        self._model = DealProbabilityModel()

    def parse_listings(self, raw_items: list[dict[str, Any]]) -> list[ListingCandidate]:
        return [ListingCandidate.from_raw(item) for item in raw_items]

    def score_listings(
        self,
        listings: list[ListingCandidate],
        strategy: TourStrategyBundle | None = None,
    ) -> list[ValuedListing]:
        if strategy is not None:
            return [
                self._model.evaluate_listing(
                    item,
                    weights=strategy.model_weights,
                    ips_min_propensity=strategy.ips_min_propensity,
                    calibration_tau=strategy.calibration_tau,
                    ood_energy_limit=strategy.ood_energy_limit,
                    min_deal_prob_floor=strategy.min_deal_prob_floor,
                )
                for item in listings
            ]
        return [self._model.evaluate_listing(item) for item in listings]

    def calibrate_tau(self, records: list[dict[str, Any]]) -> TourCalibReport:
        return self._model.calibrate_tau(records)

    def softmax(self, logits: list[float], tau: float = 1.0) -> list[float]:
        return logsumexp_softmax(logits, tau=tau)

    def softmax_decimal_oracle(self, logits: list[float], tau: float = 1.0) -> list[float]:
        return decimal_logsumexp_softmax(logits, tau=tau)
