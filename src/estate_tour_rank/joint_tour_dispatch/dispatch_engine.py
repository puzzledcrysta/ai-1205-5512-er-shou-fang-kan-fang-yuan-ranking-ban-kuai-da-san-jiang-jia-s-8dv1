from __future__ import annotations

from estate_tour_rank.joint_tour_dispatch.contracts import (
    BATCH_EMPTY,
    BATCH_FULL,
    BATCH_PARTIAL,
    BUYER_DISPATCHED,
    REASON_AGENT_OVERLOAD,
    REASON_COMPOUND_SPACING,
    REASON_CONTENTION_EXHAUSTED,
    REASON_INSUFFICIENT_CANDIDATES,
    REASON_SUBMARKET_QUOTA,
    REASON_UNKNOWN_LISTING,
    BuyerRejection,
    BuyerRequirement,
    DispatchedItinerary,
    JointBatchRequest,
    ScoredBuyerPool,
)
from estate_tour_rank.listing_value_scorer.contracts import ListingCandidate
from estate_tour_rank.price_drop_freshness.contracts import FreshnessScoredListing

# Fixed adjudication priority when several hard constraints block the same buyer.
_REASON_PRIORITY: tuple[str, ...] = (
    REASON_AGENT_OVERLOAD,
    REASON_COMPOUND_SPACING,
    REASON_SUBMARKET_QUOTA,
    REASON_INSUFFICIENT_CANDIDATES,
)


class JointDispatchEngine:
    """Stateless deterministic adjudicator for concurrent multi-buyer tour batches.

    Boundary rules enforced here:
      * a listing can occupy at most one buyer itinerary (global occupancy set);
      * per-agent exposure, compound sliding-window spacing and submarket caps are
        hard constraints — an itinerary violating any of them is never dispatched;
      * only fully satisfiable buyers are finalized, everyone else is deferred with
        an explicit reason without blocking the rest of the batch;
      * every decision is keyed by (score, listing_id) so reruns are byte-stable.
    """

    @staticmethod
    def _score_key(item: FreshnessScoredListing) -> tuple[float, str]:
        return (-item.freshness_score, item.valued.listing.listing_id)

    def build_pools(
        self,
        request: JointBatchRequest,
        scored_listings: list[FreshnessScoredListing],
        pre_occupied: set[str],
    ) -> list[ScoredBuyerPool]:
        scored_by_id = {item.valued.listing.listing_id: item for item in scored_listings}
        pools: list[ScoredBuyerPool] = []
        for buyer in request.buyers:
            unknown = [lid for lid in buyer.candidate_listing_ids if lid not in scored_by_id]
            known = [scored_by_id[lid] for lid in buyer.candidate_listing_ids if lid in scored_by_id]
            eligible = [item for item in known if item.valued.listing.verified]
            eligible.sort(key=self._score_key)
            pre_held = tuple(
                sorted(
                    {
                        lid
                        for lid in buyer.candidate_listing_ids
                        if lid in pre_occupied and lid in scored_by_id
                    }
                )
            )
            pools.append(
                ScoredBuyerPool(
                    buyer=buyer,
                    candidates=tuple(eligible),
                    unknown_ids=tuple(sorted(unknown)),
                    pre_occupied_ids=pre_held,
                )
            )
        return pools

    # ------------------------------------------------------------------
    # Hard-constraint primitives
    # ------------------------------------------------------------------

    @staticmethod
    def _violates(
        buyer: BuyerRequirement,
        candidate: ListingCandidate,
        selected: list[FreshnessScoredListing],
        occupied: set[str],
    ) -> str | None:
        lid = candidate.listing_id
        if lid in occupied:
            return REASON_CONTENTION_EXHAUSTED
        agent_count = sum(
            1 for item in selected if item.valued.listing.agent_id == candidate.agent_id
        )
        if agent_count >= buyer.max_per_agent:
            return REASON_AGENT_OVERLOAD
        lookback = max(0, buyer.compound_window_span - 1)
        window = selected[-lookback:] if lookback else []
        compound_hits = sum(
            1 for item in window if item.valued.listing.compound_id == candidate.compound_id
        )
        if compound_hits >= buyer.max_per_compound:
            return REASON_COMPOUND_SPACING
        cap = buyer.submarket_caps.get(candidate.submarket)
        if cap is not None:
            sub_count = sum(
                1 for item in selected if item.valued.listing.submarket == candidate.submarket
            )
            if sub_count >= cap:
                return REASON_SUBMARKET_QUOTA
        return None

    def _backtrack_pack(
        self,
        pool: ScoredBuyerPool,
        occupied: set[str],
    ) -> list[FreshnessScoredListing] | None:
        """Exact feasibility search; candidate order makes the first solution score-optimal."""
        buyer = pool.buyer
        chosen: list[FreshnessScoredListing] = []
        used: set[str] = set()

        def search() -> bool:
            if len(chosen) == buyer.slot_count:
                return True
            for item in pool.candidates:
                lid = item.valued.listing.listing_id
                if lid in used:
                    continue
                if self._violates(buyer, item.valued.listing, chosen, occupied) is not None:
                    continue
                used.add(lid)
                chosen.append(item)
                if search():
                    return True
                chosen.pop()
                used.discard(lid)
            return False

        return chosen if search() else None

    def _backtrack_with_mask(
        self,
        pool: ScoredBuyerPool,
        occupied: set[str],
        disabled: frozenset[str],
    ) -> list[FreshnessScoredListing] | None:
        """Exact feasibility search with selected constraint families relaxed."""
        buyer = pool.buyer
        chosen: list[FreshnessScoredListing] = []
        used: set[str] = set()

        def search() -> bool:
            if len(chosen) == buyer.slot_count:
                return True
            for item in pool.candidates:
                lid = item.valued.listing.listing_id
                if lid in used:
                    continue
                reason = self._violates(buyer, item.valued.listing, chosen, occupied)
                if reason is not None and reason not in disabled:
                    continue
                used.add(lid)
                chosen.append(item)
                if search():
                    return True
                chosen.pop()
                used.discard(lid)
            return False

        return chosen if search() else None

    def _attribute_failure(
        self,
        pool: ScoredBuyerPool,
        occupied: set[str],
    ) -> BuyerRejection:
        """Relaxed exact probes attribute the binding hard constraint deterministically."""
        buyer = pool.buyer
        if pool.unknown_ids:
            return BuyerRejection(
                buyer_id=buyer.buyer_id,
                reason_code=REASON_UNKNOWN_LISTING,
                detail="candidate_listing_ids reference listings absent from the submitted pool",
                offender_listing_ids=pool.unknown_ids,
            )

        eligible_ids = tuple(
            sorted(item.valued.listing.listing_id for item in pool.candidates)
        )
        # Relax every local hard constraint but keep global listing exclusivity:
        # if even that cannot fill the slate, the pool itself is too small.
        relaxed_all = self._backtrack_with_mask(
            pool,
            occupied,
            disabled=frozenset(
                {REASON_AGENT_OVERLOAD, REASON_COMPOUND_SPACING, REASON_SUBMARKET_QUOTA}
            ),
        )
        if relaxed_all is None:
            if pool.pre_occupied_ids and len(pool.candidates) < buyer.slot_count:
                return BuyerRejection(
                    buyer_id=buyer.buyer_id,
                    reason_code=REASON_CONTENTION_EXHAUSTED,
                    detail="eligible listings were already locked by earlier confirmed batches",
                    offender_listing_ids=pool.pre_occupied_ids,
                )
            return BuyerRejection(
                buyer_id=buyer.buyer_id,
                reason_code=REASON_INSUFFICIENT_CANDIDATES,
                detail=(
                    f"only {len(pool.candidates)} eligible listings for {buyer.slot_count} requested slots"
                ),
                offender_listing_ids=eligible_ids,
            )

        # Relax one family at a time; the first family (fixed priority) whose relaxation
        # yields a full feasible itinerary is the binding constraint.
        detail_map = {
            REASON_AGENT_OVERLOAD: f"max_listings_per_agent={buyer.max_per_agent} would be exceeded",
            REASON_COMPOUND_SPACING: (
                f"compound window_span={buyer.compound_window_span}, max_per_compound={buyer.max_per_compound} would be broken"
            ),
            REASON_SUBMARKET_QUOTA: "declared submarket_caps would be exceeded",
        }
        offenders_map = self._collect_offenders(pool, occupied)
        for reason in _REASON_PRIORITY:
            if reason == REASON_INSUFFICIENT_CANDIDATES:
                continue
            probe = self._backtrack_with_mask(pool, occupied, disabled=frozenset({reason}))
            if probe is not None:
                return BuyerRejection(
                    buyer_id=buyer.buyer_id,
                    reason_code=reason,
                    detail=detail_map[reason],
                    offender_listing_ids=tuple(offenders_map[reason]),
                )

        # Multiple families bind simultaneously; report the highest-priority one.
        dominant = _REASON_PRIORITY[0]
        return BuyerRejection(
            buyer_id=buyer.buyer_id,
            reason_code=dominant,
            detail=detail_map[dominant],
            offender_listing_ids=tuple(offenders_map[dominant]),
        )

    def _collect_offenders(
        self,
        pool: ScoredBuyerPool,
        occupied: set[str],
    ) -> dict[str, list[str]]:
        """List the listings each constraint family would block in score order."""
        buyer = pool.buyer
        offenders: dict[str, list[str]] = {reason: [] for reason in _REASON_PRIORITY}
        selected: list[FreshnessScoredListing] = []
        for item in pool.candidates:
            if len(selected) >= buyer.slot_count:
                break
            lid = item.valued.listing.listing_id
            reason = self._violates(buyer, item.valued.listing, selected, occupied)
            if reason is None:
                selected.append(item)
            elif reason in offenders:
                offenders[reason].append(lid)
            else:
                offenders[REASON_INSUFFICIENT_CANDIDATES].append(lid)
        return offenders

    # ------------------------------------------------------------------
    # Batch adjudication
    # ------------------------------------------------------------------

    def adjudicate(
        self,
        request: JointBatchRequest,
        scored_listings: list[FreshnessScoredListing],
        pre_occupied: set[str],
    ) -> tuple[list[DispatchedItinerary], list[BuyerRejection], set[str]]:
        pools = self.build_pools(request, scored_listings, pre_occupied)

        # Phase A — independent feasibility. Infeasible buyers are parked first so
        # they can never consume listings needed by buyers that can be finalized.
        feasible: list[ScoredBuyerPool] = []
        rejections: list[BuyerRejection] = []
        for pool in pools:
            plan = self._backtrack_pack(pool, occupied=pre_occupied)
            if plan is None:
                rejections.append(self._attribute_failure(pool, occupied=pre_occupied))
            else:
                feasible.append(pool)

        # Phase B — joint packing. Most-constrained buyer first (smallest eligible
        # pool, then larger demand, then buyer_id) keeps contention deterministic.
        feasible.sort(
            key=lambda p: (
                len(p.candidates),
                -p.buyer.slot_count,
                p.buyer.buyer_id,
            )
        )
        global_occupied: set[str] = set(pre_occupied)
        itineraries: list[DispatchedItinerary] = []
        for pool in feasible:
            plan = self._backtrack_pack(pool, occupied=global_occupied)
            if plan is None:
                contested = tuple(
                    sorted(
                        lid
                        for lid in pool.buyer.candidate_listing_ids
                        if lid in global_occupied
                    )
                )
                rejections.append(
                    BuyerRejection(
                        buyer_id=pool.buyer.buyer_id,
                        reason_code=REASON_CONTENTION_EXHAUSTED,
                        detail="independently feasible, but every remaining arrangement collides with listings locked by other buyers in this batch",
                        offender_listing_ids=contested,
                    )
                )
                continue
            itinerary = self._materialize(pool.buyer, plan)
            itineraries.append(itinerary)
            global_occupied.update(itinerary.listing_ids)

        # Phase C — independent full re-validation gate. Nothing invalid is ever dispatched.
        self._revalidate(request.buyers, itineraries, pre_occupied)
        itineraries.sort(key=lambda item: item.buyer_id)
        rejections.sort(key=lambda item: item.buyer_id)
        return itineraries, rejections, global_occupied

    def _materialize(
        self,
        buyer: BuyerRequirement,
        plan: list[FreshnessScoredListing],
    ) -> DispatchedItinerary:
        listing_ids = tuple(item.valued.listing.listing_id for item in plan)
        compounds = tuple(item.valued.listing.compound_id for item in plan)
        submarkets = tuple(item.valued.listing.submarket for item in plan)
        agents = tuple(item.valued.listing.agent_id for item in plan)
        agent_counts: dict[str, int] = {}
        submarket_counts: dict[str, int] = {}
        for item in plan:
            lst = item.valued.listing
            agent_counts[lst.agent_id] = agent_counts.get(lst.agent_id, 0) + 1
            submarket_counts[lst.submarket] = submarket_counts.get(lst.submarket, 0) + 1
        return DispatchedItinerary(
            buyer_id=buyer.buyer_id,
            status=BUYER_DISPATCHED,
            slot_count=len(plan),
            listing_ids=listing_ids,
            compounds=compounds,
            submarkets=submarkets,
            agents=agents,
            agent_counts=agent_counts,
            submarket_counts=submarket_counts,
            tour_scores=tuple(round(item.freshness_score, 6) for item in plan),
        )

    def _revalidate(
        self,
        buyers: tuple[BuyerRequirement, ...],
        itineraries: list[DispatchedItinerary],
        pre_occupied: set[str],
    ) -> None:
        """Independent end-to-end gate: replay every itinerary against every hard constraint."""
        requirements = {buyer.buyer_id: buyer for buyer in buyers}
        seen: set[str] = set(pre_occupied)
        for itinerary in itineraries:
            if itinerary.status != BUYER_DISPATCHED:
                raise RuntimeError(f"non-dispatched buyer {itinerary.buyer_id} reached validation gate")
            buyer = requirements[itinerary.buyer_id]
            if itinerary.slot_count != buyer.slot_count:
                raise RuntimeError(
                    f"buyer {itinerary.buyer_id} dispatched {itinerary.slot_count} slots, required {buyer.slot_count}"
                )
            if len(itinerary.listing_ids) != len(set(itinerary.listing_ids)):
                raise RuntimeError(f"buyer {itinerary.buyer_id} visits the same listing twice")
            agent_counts: dict[str, int] = {}
            submarket_counts: dict[str, int] = {}
            recent_compounds: list[str] = []
            lookback = max(0, buyer.compound_window_span - 1)
            for idx, lid in enumerate(itinerary.listing_ids):
                if lid in seen:
                    raise RuntimeError(f"listing {lid} double-booked across joint batch")
                seen.add(lid)
                agent_id = itinerary.agents[idx]
                agent_counts[agent_id] = agent_counts.get(agent_id, 0) + 1
                if agent_counts[agent_id] > buyer.max_per_agent:
                    raise RuntimeError(
                        f"buyer {itinerary.buyer_id} exceeds max_per_agent={buyer.max_per_agent} for {agent_id}"
                    )
                compound_id = itinerary.compounds[idx]
                window = recent_compounds[-lookback:] if lookback else []
                if sum(1 for cid in window if cid == compound_id) >= buyer.max_per_compound:
                    raise RuntimeError(
                        f"buyer {itinerary.buyer_id} breaks compound spacing at {compound_id}"
                    )
                recent_compounds.append(compound_id)
                submarket = itinerary.submarkets[idx]
                submarket_counts[submarket] = submarket_counts.get(submarket, 0) + 1
                cap = buyer.submarket_caps.get(submarket)
                if cap is not None and submarket_counts[submarket] > cap:
                    raise RuntimeError(
                        f"buyer {itinerary.buyer_id} exceeds submarket cap {cap} at {submarket}"
                    )
            if dict(sorted(agent_counts.items())) != itinerary.agent_counts:
                raise RuntimeError(f"buyer {itinerary.buyer_id} agent_counts mismatch at validation gate")
            if dict(sorted(submarket_counts.items())) != itinerary.submarket_counts:
                raise RuntimeError(f"buyer {itinerary.buyer_id} submarket_counts mismatch at validation gate")

    @staticmethod
    def resolve_batch_status(total_buyers: int, dispatched_count: int) -> str:
        if dispatched_count == 0:
            return BATCH_EMPTY
        if dispatched_count == total_buyers:
            return BATCH_FULL
        return BATCH_PARTIAL
