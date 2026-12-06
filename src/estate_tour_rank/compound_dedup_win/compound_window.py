from __future__ import annotations

from estate_tour_rank.compound_dedup_win.contracts import (
    CompoundConflictNote,
    CompoundDedupOutput,
    DedupWindowSlot,
)
from estate_tour_rank.price_drop_freshness.contracts import FreshnessScoredListing
from estate_tour_rank.tour_strategy_registry.contracts import CompoundDedupConfig


class CompoundWindowEngine:
    """Residential compound sliding-window dedup with deterministic constraint priority."""

    BASE_PRIORITIES: dict[str, int] = {
        "unverified_listing_veto": 110,
        "urgent_drop_preserve": 85,
        "compound_window_dedup": 65,
        "floor_repeat_damp": 35,
    }

    def __init__(self) -> None:
        self._cached_hash: str = ""
        self._priority_index: dict[str, int] = {}
        self.cache_resets: int = 0

    def sync_cache(self, config_hash: str, cfg: CompoundDedupConfig) -> dict[str, int]:
        if self._cached_hash == config_hash and self._priority_index:
            return self._priority_index
        merged = dict(self.BASE_PRIORITIES)
        merged.update(cfg.constraint_priorities)
        self._priority_index = {k: v for k, v in sorted(merged.items(), key=lambda kv: (-kv[1], kv[0]))}
        self._cached_hash = config_hash
        self.cache_resets += 1
        return self._priority_index

    def drop_cache(self, incoming_hash: str) -> None:
        if incoming_hash != self._cached_hash:
            self._priority_index.clear()
            self._cached_hash = ""
            self.cache_resets += 1

    @staticmethod
    def arbitrate_constraints(
        item: FreshnessScoredListing,
        compound_conflict: bool,
        floor_repeated: bool,
        priorities: dict[str, int],
    ) -> tuple[float, CompoundConflictNote | None]:
        listing = item.valued.listing
        fired: list[str] = []
        if not listing.verified:
            fired.append("unverified_listing_veto")
        if item.active_price_drop and listing.price_drop_pct >= 0.05:
            fired.append("urgent_drop_preserve")
        if compound_conflict:
            fired.append("compound_window_dedup")
        if floor_repeated:
            fired.append("floor_repeat_damp")

        if not fired:
            return item.freshness_score, None

        ordered = sorted(fired, key=lambda c: (-priorities.get(c, 0), c))
        winner = ordered[0]
        win_prio = priorities.get(winner, 0)
        score = item.freshness_score
        if winner == "unverified_listing_veto":
            score = 0.0
        elif winner == "urgent_drop_preserve":
            score *= 0.94 if compound_conflict else 1.04
        elif winner == "compound_window_dedup":
            score *= 0.52
        elif winner == "floor_repeat_damp":
            score *= 0.88

        note = CompoundConflictNote(
            listing_id=listing.listing_id,
            triggered_constraints=tuple(ordered),
            dominant_constraint=winner,
            dominant_priority=win_prio,
        )
        return round(score, 6), note

    def deduplicate(
        self,
        items: list[FreshnessScoredListing],
        cfg: CompoundDedupConfig,
        config_hash: str,
        limit: int | None = None,
    ) -> CompoundDedupOutput:
        priorities = self.sync_cache(config_hash=config_hash, cfg=cfg)
        verified_items = [x for x in items if x.valued.listing.verified]
        vetoed = sorted(
            [x for x in items if not x.valued.listing.verified],
            key=lambda x: x.valued.listing.listing_id,
        )
        # Canonical ordering guarantees permutation invariance
        remaining = sorted(
            verified_items,
            key=lambda x: (-x.freshness_score, x.valued.listing.listing_id),
        )
        cap = len(remaining) if limit is None else max(0, min(int(limit), len(remaining)))
        admitted: list[DedupWindowSlot] = []
        notes: list[CompoundConflictNote] = []
        recent_compounds: list[str] = []
        recent_floors: list[str] = []
        lookback = max(0, cfg.window_span - 1)

        for pos in range(1, cap + 1):
            win_compounds = recent_compounds[-lookback:] if lookback > 0 else []
            prev_floor = recent_floors[-1] if recent_floors else ""
            best_idx = 0
            best_key: tuple[float, str] | None = None
            best_score = 0.0
            best_hits = 0
            best_note: CompoundConflictNote | None = None
            best_suppressed = False

            for idx, cand in enumerate(remaining):
                lst = cand.valued.listing
                hits = sum(1 for cid in win_compounds if cid == lst.compound_id)
                cmp_conflict = hits >= cfg.max_per_compound
                floor_rep = bool(prev_floor and lst.floor_band == prev_floor)
                adj, note = self.arbitrate_constraints(cand, cmp_conflict, floor_rep, priorities)
                key = (-adj, lst.listing_id)
                if best_key is None or key < best_key:
                    best_key = key
                    best_idx = idx
                    best_score = adj
                    best_hits = hits + 1
                    best_note = note
                    best_suppressed = cmp_conflict

            picked = remaining.pop(best_idx)
            picked_lst = picked.valued.listing
            recent_compounds.append(picked_lst.compound_id)
            recent_floors.append(picked_lst.floor_band)
            if best_note is not None:
                notes.append(best_note)
            admitted.append(
                DedupWindowSlot(
                    position=pos,
                    fresh_listing=picked,
                    dedup_adjusted_score=best_score,
                    compound_hits_in_window=best_hits,
                    suppressed_by_dedup=best_suppressed,
                    conflict_note=best_note,
                )
            )

        return CompoundDedupOutput(
            admitted_slots=admitted,
            vetoed_listings=vetoed,
            conflict_notes=notes,
            config_hash=config_hash,
        )
