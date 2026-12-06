from __future__ import annotations

import math
from decimal import Decimal, getcontext

from estate_tour_rank.listing_value_scorer.contracts import (
    ListingCandidate,
    TourCalibReport,
    ValuedListing,
)


def logsumexp_stable(logits: list[float] | tuple[float, ...]) -> float:
    if not logits:
        return 0.0
    m = max(logits)
    acc = sum(math.exp(x - m) for x in logits)
    return m + math.log(max(1e-18, acc))


def logsumexp_softmax(logits: list[float] | tuple[float, ...], tau: float = 1.0) -> list[float]:
    if not logits:
        return []
    t = max(1e-4, float(tau))
    scaled = [float(x) / t for x in logits]
    lse = logsumexp_stable(scaled)
    return [math.exp(x - lse) for x in scaled]


def decimal_logsumexp_softmax(logits: list[float] | tuple[float, ...], tau: float = 1.0) -> list[float]:
    if not logits:
        return []
    getcontext().prec = 50
    t = Decimal(str(max(1e-4, float(tau))))
    scaled = [Decimal(str(x)) / t for x in logits]
    m = max(scaled)
    exps = [(x - m).exp() for x in scaled]
    denom = sum(exps)
    return [float(e / denom) for e in exps]


def stable_prob_logistic(val: float) -> float:
    if val >= 0.0:
        return 1.0 / (1.0 + math.exp(-val))
    ev = math.exp(val)
    return ev / (1.0 + ev)


class DealProbabilityModel:
    """Buyer-fit & deal probability scorer with IPS debiasing and energy OOD rejection."""

    DEFAULT_MODEL_WEIGHTS: dict[str, float] = {
        "historical_tour_ctr": 1.30,
        "school_district_score": 0.95,
        "price_per_sqm_edge": 0.80,
        "layout_fit": 0.70,
        "transit_access": 0.60,
        "commute_penalty": -0.50,
    }

    @staticmethod
    def ips_propensity_multiplier(click_pos: int, min_propensity: float) -> float:
        pos = max(1, int(click_pos))
        floor = min(1.0, max(0.01, float(min_propensity)))
        propensity = max(floor, 1.0 / (1.0 + 0.40 * math.log2(pos)))
        return min(5.5, 1.0 / propensity)

    def evaluate_listing(
        self,
        item: ListingCandidate,
        weights: dict[str, float] | None = None,
        ips_min_propensity: float = 0.06,
        calibration_tau: float = 1.20,
        ood_energy_limit: float = 2.40,
        min_deal_prob_floor: float = 0.10,
    ) -> ValuedListing:
        w = weights if weights else self.DEFAULT_MODEL_WEIGHTS
        ips_mult = self.ips_propensity_multiplier(item.click_pos, ips_min_propensity)
        debiased_ctr = item.historical_tour_ctr * (1.0 + 0.22 * math.log1p(ips_mult - 1.0))
        commute_pen = math.log1p(item.commute_km) / 3.2
        signals = {
            "historical_tour_ctr": debiased_ctr,
            "school_district_score": item.school_district_score,
            "price_per_sqm_edge": item.price_per_sqm_edge,
            "layout_fit": item.layout_fit,
            "transit_access": item.transit_access,
            "commute_penalty": commute_pen,
        }
        raw_score = sum(float(w.get(k, 0.0)) * val for k, val in signals.items())
        tau = max(0.05, float(calibration_tau))
        deal_prob = stable_prob_logistic(raw_score / tau)

        # Energy-based uncertainty proxy on bounded pseudo-heads
        pseudo_heads = (raw_score, item.school_district_score * 1.4, item.price_per_sqm_edge * 1.2)
        energy = -tau * logsumexp_stable([h / tau for h in pseudo_heads])
        extreme_feat = any(
            abs(v) > 20.0
            for v in (
                item.historical_tour_ctr,
                item.school_district_score,
                item.price_per_sqm_edge,
                item.layout_fit,
                item.transit_access,
            )
        )
        ood_triggered = extreme_feat or abs(raw_score) > 18.0 or (-energy) > (ood_energy_limit * 4.0)
        if ood_triggered:
            return ValuedListing(
                listing=item,
                ips_multiplier=round(ips_mult, 6),
                debiased_ctr=round(debiased_ctr, 6),
                raw_score=round(raw_score, 6),
                deal_probability=round(min(min_deal_prob_floor, 0.09), 6),
                energy_score=round(energy, 6),
                ood_flagged=True,
                fallback_tag="ood_listing_clamped",
                signals=signals,
            )
        if deal_prob < min_deal_prob_floor:
            return ValuedListing(
                listing=item,
                ips_multiplier=round(ips_mult, 6),
                debiased_ctr=round(debiased_ctr, 6),
                raw_score=round(raw_score, 6),
                deal_probability=round(min_deal_prob_floor * 0.85, 6),
                energy_score=round(energy, 6),
                ood_flagged=False,
                fallback_tag="low_prob_floor",
                signals=signals,
            )
        return ValuedListing(
            listing=item,
            ips_multiplier=round(ips_mult, 6),
            debiased_ctr=round(debiased_ctr, 6),
            raw_score=round(raw_score, 6),
            deal_probability=round(deal_prob, 6),
            energy_score=round(energy, 6),
            ood_flagged=False,
            fallback_tag="",
            signals=signals,
        )

    @staticmethod
    def compute_ece(records: list[dict[str, object]], tau: float, n_bins: int = 8) -> float:
        if not records:
            return 0.0
        buckets: list[list[tuple[float, int]]] = [[] for _ in range(max(2, n_bins))]
        for rec in records:
            scores = [float(x) for x in list(rec["scores"])]
            label = int(rec["label"])
            probs = logsumexp_softmax(scores, tau=tau)
            best_i = max(range(len(probs)), key=lambda i: probs[i])
            conf = probs[best_i]
            correct = 1 if best_i == label else 0
            idx = min(len(buckets) - 1, int(conf * len(buckets)))
            buckets[idx].append((conf, correct))
        total = len(records)
        ece = 0.0
        for bucket in buckets:
            if not bucket:
                continue
            avg_c = sum(c for c, _ in bucket) / len(bucket)
            avg_a = sum(a for _, a in bucket) / len(bucket)
            ece += (len(bucket) / total) * abs(avg_a - avg_c)
        return ece

    def calibrate_tau(self, records: list[dict[str, object]]) -> TourCalibReport:
        if not records:
            return TourCalibReport(1.0, 0.0, 0.0, 0)
        ece_before = self.compute_ece(records, tau=1.0)
        best_tau = 1.0
        best_ece = ece_before
        for tick in range(50, 410, 5):
            candidate = tick / 100.0
            ece_val = self.compute_ece(records, tau=candidate)
            if ece_val < best_ece:
                best_ece = ece_val
                best_tau = candidate
        return TourCalibReport(
            optimal_tau=round(best_tau, 4),
            ece_before=round(ece_before, 6),
            ece_after=round(best_ece, 6),
            record_count=len(records),
        )
