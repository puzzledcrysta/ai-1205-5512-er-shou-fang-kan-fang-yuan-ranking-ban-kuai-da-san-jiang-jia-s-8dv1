from __future__ import annotations

import math

from estate_tour_rank.listing_value_scorer.contracts import ValuedListing
from estate_tour_rank.price_drop_freshness.contracts import (
    DropWindowSpec,
    DropWindowSummary,
    FreshnessScoredListing,
)
from estate_tour_rank.tour_strategy_registry.contracts import DropFreshnessConfig


class DropDecayEngine:
    """Half-open [drop_ts, expiry_ts) price-drop freshness decay engine."""

    @staticmethod
    def classify_drop_window(item: ValuedListing, now_ts: int, min_drop_pct: float) -> tuple[bool, str, float]:
        listing = item.listing
        if listing.price_drop_pct < min_drop_pct or listing.drop_ts <= 0 or listing.drop_expiry_ts <= listing.drop_ts:
            return False, "no_qualifying_drop", 0.0
        window = DropWindowSpec(drop_ts=listing.drop_ts, expiry_ts=listing.drop_expiry_ts)
        if now_ts < window.drop_ts:
            return False, "drop_not_yet_effective", 0.0
        if now_ts >= window.expiry_ts:
            return False, "drop_window_expired", (now_ts - window.drop_ts) / 86400.0
        age_days = (now_ts - window.drop_ts) / 86400.0
        return True, "active_price_drop", age_days

    @staticmethod
    def bucket_drop_age(age_days: float) -> str:
        if age_days < 0.0:
            return "invalid"
        if 0.0 <= age_days < 1.0:
            return "fresh_24h"
        if 1.0 <= age_days < 3.0:
            return "recent_72h"
        if 3.0 <= age_days < 7.0:
            return "mid_week"
        return "aging"

    @staticmethod
    def resolve_urgency_tier(drop_pct: float, age_days: float, active: bool) -> str:
        if not active:
            return "baseline"
        if drop_pct >= 0.07 and age_days < 2.0:
            return "critical_drop"
        if drop_pct >= 0.04 and age_days < 4.0:
            return "moderate_drop"
        return "standard_drop"

    def evaluate(
        self,
        item: ValuedListing,
        now_ts: int,
        cfg: DropFreshnessConfig,
    ) -> FreshnessScoredListing:
        active, status, age_days = self.classify_drop_window(item, now_ts, cfg.min_drop_pct)
        if not active:
            mult = 1.0
            if item.ood_flagged:
                mult *= 0.45
            return FreshnessScoredListing(
                valued=item,
                active_price_drop=False,
                drop_age_days=round(age_days, 4),
                freshness_multiplier=round(mult, 6),
                freshness_score=round(item.deal_probability * mult, 6),
                drop_status=status,
                urgency_tier="baseline",
            )

        decay = math.pow(0.5, age_days / cfg.half_life_days)
        pct_scale = min(1.5, item.listing.price_drop_pct / max(0.01, cfg.min_drop_pct) * 0.35)
        mult = 1.0 + cfg.urgent_drop_boost * decay * (0.65 + pct_scale)
        if item.ood_flagged:
            mult *= 0.45
        tier = self.resolve_urgency_tier(item.listing.price_drop_pct, age_days, active=True)
        return FreshnessScoredListing(
            valued=item,
            active_price_drop=True,
            drop_age_days=round(age_days, 4),
            freshness_multiplier=round(mult, 6),
            freshness_score=round(item.deal_probability * mult, 6),
            drop_status=self.bucket_drop_age(age_days),
            urgency_tier=tier,
        )

    @staticmethod
    def summarize_results(results: list[FreshnessScoredListing]) -> DropWindowSummary:
        hist: dict[str, int] = {}
        tiers: dict[str, int] = {}
        active_ages: list[float] = []
        expired_cnt = 0
        for row in results:
            hist[row.drop_status] = hist.get(row.drop_status, 0) + 1
            tiers[row.urgency_tier] = tiers.get(row.urgency_tier, 0) + 1
            if row.active_price_drop:
                active_ages.append(row.drop_age_days)
            elif row.drop_status == "drop_window_expired":
                expired_cnt += 1
        mean_age = round(sum(active_ages) / len(active_ages), 4) if active_ages else 0.0
        return DropWindowSummary(
            total_evaluated=len(results),
            active_drop_count=len(active_ages),
            expired_drop_count=expired_cnt,
            mean_active_age_days=mean_age,
            bucket_histogram=hist,
            tier_counts=tiers,
        )
