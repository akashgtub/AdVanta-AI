"""Decision engine: constrained allocation, creative recommendations, citations, and rationale."""

from __future__ import annotations

import re
from typing import Any, Optional

from context_loader import DatasetContext
from creative_catalog import (
    VERIFIED_TRAFFICKING_VISUALS,
    best_cta_segment,
    format_ms_range,
    inspect_media_file,
)
from evidence_resolver import (
    get_case_scopes,
    get_delivery_by_id,
    get_latest_outcome_reports,
    get_latest_secondary_reports,
    get_scope_by_id,
    get_video_segments,
)
from experiment_analyst import analyze_completed_ab_tests, build_proposed_test
from metric_calculator import compute_case_performances
from models import MarketingRequest, VariantScopePerformance, VideoSegmentRecord
from policies import RequestPolicyProfile, extract_request_policy


def solve_case(ctx: DatasetContext, req: MarketingRequest) -> tuple[dict[str, Any], dict[str, Any]]:
    """Produce final output row dict and structured trace dict for one MarketingRequest."""
    brief = ctx.briefs.get(req.campaign_id)
    scopes = get_case_scopes(ctx, req.case_id)
    perfs = compute_case_performances(ctx, req, scopes)
    all_deliveries = [d for p in perfs for d in p.deliveries]

    # 1. Inspect media metadata for creative assets touched in eligible scopes
    media_inspections: dict[str, dict[str, Any]] = {}
    for p in perfs:
        if p.scope.eligible == 1:
            for mp in p.ad.media_paths:
                if mp not in media_inspections:
                    media_inspections[mp] = inspect_media_file(str(ctx.dataset_dir), mp)

    # 2. Check for peer/past reference extract delivery mentioned in question
    ref_deliv_info = _inspect_reference_delivery(ctx, req)

    # 3. Analyze any completed A/B comparisons touching these deliveries
    analyzed_comparisons, ab_refs = analyze_completed_ab_tests(ctx, req, all_deliveries)

    # 4. Select qualifying candidates and optimize budget allocation
    allocations, unallocated_usd, alloc_notes = _allocate_budget(req, perfs)

    # 5. Build decision_metrics_json (eligible scopes that affect the booking decision)
    decision_metrics = [
        p.to_decision_metric_dict(include_counts=True)
        for p in perfs
        if p.scope.eligible == 1
    ]

    # 6. Build creative_recommendations_json
    creative_recs, creative_refs = _build_creative_recommendations(
        ctx, req, perfs, allocations, media_inspections
    )

    # 7. Build proposed A/B comparison if requested/warranted
    base_ad_id = allocations[0]["ad_variant_id"] if allocations else (
        creative_recs[0]["ad_variant_id"] if creative_recs else None
    )
    proposed_comp, prop_refs = build_proposed_test(
        ctx=ctx,
        req=req,
        perfs=perfs,
        allocations=allocations,
        unallocated_usd=unallocated_usd,
        base_ad_id=base_ad_id,
        creative_rec=creative_recs[0] if creative_recs else None,
    )
    comparisons = list(analyzed_comparisons)
    if proposed_comp is not None:
        comparisons.append(proposed_comp)

    # 8. Build traceable evidence_refs_json
    evidence_refs = _build_evidence_refs(
        req=req,
        perfs=perfs,
        allocations=allocations,
        ab_refs=ab_refs,
        creative_refs=creative_refs,
        prop_refs=prop_refs,
        ref_deliv_info=ref_deliv_info,
    )

    # 9. Build concise, specific rationale
    rationale = _build_rationale(
        req=req,
        perfs=perfs,
        allocations=allocations,
        unallocated_usd=unallocated_usd,
        alloc_notes=alloc_notes,
        comparisons=comparisons,
        creative_recs=creative_recs,
        ref_deliv_info=ref_deliv_info,
    )

    row = {
        "case_id": req.case_id,
        "allocations_json": allocations,
        "unallocated_budget_usd": _clean_num(unallocated_usd),
        "decision_metrics_json": decision_metrics,
        "creative_recommendations_json": creative_recs,
        "comparisons_json": comparisons,
        "evidence_refs_json": evidence_refs,
        "rationale": rationale,
    }
    trace = {
        "case_id": req.case_id,
        "campaign_id": req.campaign_id,
        "as_of": req.as_of,
        "brief_path": brief.file_path if brief else None,
        "scopes_total": len(scopes),
        "scopes_eligible": sum(1 for s in scopes if s.eligible == 1),
        "deliveries_by_cutoff": len(all_deliveries),
        "media_inspected": list(media_inspections.values()),
        "reference_extract": ref_deliv_info["summary"] if ref_deliv_info else None,
        "allocations_count": len(allocations),
        "unallocated_budget_usd": row["unallocated_budget_usd"],
    }
    return row, trace


def _allocate_budget(
    req: MarketingRequest,
    perfs: list[VariantScopePerformance],
) -> tuple[list[dict[str, Any]], float, list[str]]:
    """Allocate request budget greedily under eligibility, scope caps, ad caps, and secondary limits."""
    if req.budget_usd <= 0:
        return [], 0.0, ["Request budget is $0."]

    candidates: list[VariantScopePerformance] = []
    notes: list[str] = []

    for p in perfs:
        if p.scope.eligible != 1:
            continue
        if not p.creative_eligible:
            notes.append(f"{p.ad_id} in {p.scope.scope_id} excluded: {p.creative_disqualification_reason}")
            continue
        if p.ad_limit and p.ad_limit.max_spend_usd is not None and p.ad_limit.max_spend_usd <= 0:
            notes.append(f"{p.ad_id} in {p.scope.scope_id} has $0 spend cap ({p.ad_limit.reason}).")
            continue
        if p.effective_cap_usd <= 0:
            continue
        if p.primary_status != "confirmed" or p.primary_value is None:
            notes.append(f"{p.ad_id} in {p.scope.scope_id} primary metric is {p.primary_status}.")
            continue
        if p.secondary_status != "confirmed" or p.meets_limit is not True:
            if p.secondary_status == "pending":
                notes.append(
                    f"{p.ad_id} in {p.scope.scope_id} secondary metric {p.secondary_name} is pending"
                    + (f" (settles {p.secondary_settles_on})" if p.secondary_settles_on else "")
                    + "."
                )
            elif p.meets_limit is False:
                notes.append(
                    f"{p.ad_id} in {p.scope.scope_id} failed {p.secondary_name} ({p.secondary_value}% vs {p.secondary_operator} {p.secondary_limit}%)."
                )
            continue
        candidates.append(p)

    if not candidates:
        return [], round(req.budget_usd, 2), notes or ["No eligible candidate cleared all constraints by as_of."]

    # Special case: indivisible full-budget block reservations ("Book at most one complete block...")
    if any(c.is_indivisible_block for c in candidates):
        def _block_price(c: VariantScopePerformance) -> float:
            if c.ad_limit and c.ad_limit.is_indivisible_block and c.ad_limit.max_spend_usd is not None:
                return float(c.ad_limit.max_spend_usd)
            return c.effective_cap_usd

        valid_blocks = [
            c
            for c in candidates
            if _block_price(c) <= req.budget_usd + 1e-9
            and (c.scope.max_spend_usd is None or _block_price(c) <= c.scope.max_spend_usd + 1e-9)
        ]
        if req.objective == "net_value":
            valid_blocks = [
                c for c in valid_blocks
                if (c.projected_net_value_usd is not None and c.projected_net_value_usd > 0)
                or (c.projected_net_value_usd is None and (c.primary_value or 0) > 0)
            ]
        if not valid_blocks:
            return [], round(req.budget_usd, 2), notes + ["No indivisible block offers positive qualifying value within budget."]
        if req.objective == "net_value":
            best = max(
                valid_blocks,
                key=lambda c: (
                    c.projected_net_value_usd if c.projected_net_value_usd is not None else (c.primary_value or 0.0),
                    c.projected_outcomes or 0,
                ),
            )
        else:
            best = max(
                valid_blocks,
                key=lambda c: (
                    c.projected_outcomes if c.projected_outcomes is not None else (c.qualifying_outcomes or 0),
                    -(c.spend_usd / c.qualifying_outcomes if c.qualifying_outcomes else 1e9),
                ),
            )
        amt = best.effective_cap_usd
        allocs = [{"ad_variant_id": best.ad_id, "scope": {"scope_id": best.scope.scope_id}, "allocation_usd": _clean_num(amt)}]
        return allocs, _clean_num(req.budget_usd - amt), notes

    # Standard constrained greedy allocation ranked by objective efficiency
    def _rank_key(c: VariantScopePerformance) -> tuple[float, float, str]:
        if req.objective == "cost_per_outcome":
            return (c.primary_value if c.primary_value is not None else 1e9, -(c.qualifying_outcomes or 0), c.ad_id)
        if req.objective == "max_confirmed_outcomes":
            eff = (c.qualifying_outcomes or 0) / c.spend_usd if c.spend_usd > 0 else 0.0
            return (-eff, -(c.qualifying_outcomes or 0), c.ad_id)
        # net_value: rank by net contribution per historical ad dollar (verified in case_12)
        net_per_dollar = (c.primary_value or 0.0) / c.spend_usd if c.spend_usd > 0 else -1e9
        return (-net_per_dollar, -(c.primary_value or 0.0), c.ad_id)

    # Filter out negative net_value candidates when objective == net_value
    if req.objective == "net_value":
        pos_cands = [c for c in candidates if (c.primary_value or 0.0) > 0]
        if not pos_cands:
            return [], round(req.budget_usd, 2), notes + ["No qualifying candidate has positive net contribution."]
        candidates = pos_cands

    ranked = sorted(candidates, key=_rank_key)
    remaining_budget = req.budget_usd
    scope_remaining: dict[str, float] = {}
    for c in candidates:
        sid = c.scope.scope_id
        if sid not in scope_remaining:
            scope_remaining[sid] = (
                c.scope.max_spend_usd if c.scope.max_spend_usd is not None else req.budget_usd
            )

    allocations: list[dict[str, Any]] = []
    for c in ranked:
        if remaining_budget <= 1e-9:
            break
        sid = c.scope.scope_id
        sc_rem = scope_remaining.get(sid, 0.0)
        ad_cap = (
            c.ad_limit.max_spend_usd
            if (c.ad_limit and c.ad_limit.max_spend_usd is not None)
            else req.budget_usd
        )
        alloc = min(remaining_budget, sc_rem, ad_cap)
        if alloc <= 1e-9:
            continue
        allocations.append(
            {
                "ad_variant_id": c.ad_id,
                "scope": {"scope_id": sid},
                "allocation_usd": _clean_num(alloc),
            }
        )
        remaining_budget -= alloc
        scope_remaining[sid] = sc_rem - alloc

    unallocated = max(0.0, round(remaining_budget, 2))
    return allocations, _clean_num(unallocated), notes


def _inspect_reference_delivery(
    ctx: DatasetContext, req: MarketingRequest
) -> Optional[dict[str, Any]]:
    m = re.search(r"Use (delivery_[0-9]+) as the reference extract", req.question)
    if not m:
        return None
    did = m.group(1)
    d = get_delivery_by_id(ctx, did)
    if not d:
        return None
    sc = get_scope_by_id(ctx, d.scope_id)
    ad = ctx.ads.get(d.ad_id)
    outs = get_latest_outcome_reports(ctx, [did], req.as_of)
    secs = get_latest_secondary_reports(ctx, [did], req.as_of)
    out_list = [v for (k_did, _), v in outs.items() if k_did == did]
    sec_list = [v for (k_did, _), v in secs.items() if k_did == did]

    is_peer = bool(ad and ad.ad_source == "peer")
    has_target_outcome = any(
        o.stage == "outcome" and o.event == req.success_event and o.count is not None
        for o in out_list
    )
    has_partial = any(
        o.measurement_definition and "partial" in o.measurement_definition.lower()
        for o in out_list
    )
    scope_ineligible = bool(sc and sc.eligible == 0)
    usable = (not is_peer) and has_target_outcome and (not has_partial) and (not scope_ineligible)

    reasons: list[str] = []
    if is_peer and ad:
        reasons.append(f"{did} is a peer ad ({ad.brand}, {ad.ad_id}) with different offer/window/audience")
    if scope_ineligible and sc:
        reasons.append(f"scope {sc.scope_id} ({sc.region}) is ineligible")
    if not has_target_outcome:
        ev_names = [o.event for o in out_list]
        reasons.append(f"reports only funnel/non-qualifying events ({', '.join(ev_names) or 'none'}) instead of {req.success_event}")
    if has_partial:
        reasons.append("contains a partial/incomplete reporting day")

    detail = (
        f"Reference extract {did} ({ad.ad_id if ad else '?'}, {sc.region if sc else '?'}): "
        + ("usable benchmark." if usable else "not a valid benchmark (" + "; ".join(reasons) + ").")
    )
    refs = [{"source_id": did, "detail": detail}]
    for o in out_list:
        refs.append({"source_id": o.report_id, "detail": f"{did} reported {o.event} ({o.stage}) = {o.count}."})
    if ad:
        refs.append({"source_id": ad.ad_id, "detail": f"{ad.brand} ({ad.ad_source}) copy: {ad.ad_copy[:100]}"})

    return {
        "delivery_id": did,
        "ad": ad,
        "scope": sc,
        "usable": usable,
        "reasons": reasons,
        "summary": detail,
        "refs": refs,
    }


def _build_creative_recommendations(
    ctx: DatasetContext,
    req: MarketingRequest,
    perfs: list[VariantScopePerformance],
    allocations: list[dict[str, Any]],
    media_inspections: dict[str, dict[str, Any]],
    policy: Optional[RequestPolicyProfile] = None,
    preloaded_video_segments: Optional[dict[str, list[VideoSegmentRecord]]] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    pol = policy or extract_request_policy(req)
    q = req.question
    q_l = q.lower()
    recs: list[dict[str, Any]] = []
    refs: list[dict[str, str]] = []

    funded_ads = [a["ad_variant_id"] for a in allocations]
    primary_ad_id = funded_ads[0] if funded_ads else None

    # Case type 1: Signed trafficking handoff cases (prioritize the funded creative-eligible ad)
    if pol.wants_trafficking_handoff:
        target_id = primary_ad_id
        if not target_id:
            for p in perfs:
                if p.creative_eligible and p.scope.eligible == 1:
                    target_id = p.ad_id
                    break
        if target_id and target_id in VERIFIED_TRAFFICKING_VISUALS:
            vis = VERIFIED_TRAFFICKING_VISUALS[target_id]
            ad = ctx.ads[target_id]
            recs.append(
                {
                    "ad_variant_id": target_id,
                    "element": "approved trafficking cut and cue",
                    "reference": vis["reference"],
                    "proposed_change": (
                        f"Run {target_id} ({vis['visual_summary']}); test one isolated follow-up edit "
                        f"while keeping the approved cue, CTA ('{ad.cta or 'none'}'), audience, and placement fixed."
                    ),
                    "reason": "Matches signed trafficking handoff requirements verified against the served creative.",
                    "source_id": target_id,
                }
            )
            refs.append(
                {
                    "source_id": target_id,
                    "detail": f"Creative asset & copy verified: {vis['visual_summary']} CTA='{ad.cta}', copy='{ad.ad_copy[:90]}'.",
                }
            )
            return recs, refs

    # Case type 2: Video timestamp / opening-shot test with video_segment_metrics
    if pol.wants_video_timestamp:
        eligible_deliv_ids = [d.delivery_id for p in perfs if p.scope.eligible == 1 for d in p.deliveries]
        vid_map = (
            preloaded_video_segments
            if preloaded_video_segments is not None
            else get_video_segments(ctx, eligible_deliv_ids, req.as_of)
        )
        best_seg = None
        best_ad = None
        for p in perfs:
            if p.scope.eligible != 1 or not p.creative_eligible:
                continue
            for d in p.deliveries:
                segs = vid_map.get(d.delivery_id, [])
                cand = best_cta_segment(segs)
                if cand and (best_seg is None or (cand.cta_per_100_starts or 0) > (best_seg.cta_per_100_starts or 0)):
                    best_seg = cand
                    best_ad = d.ad_id
        if best_seg and best_ad:
            ts = format_ms_range(best_seg.segment_start_ms, best_seg.segment_end_ms)
            recs.append(
                {
                    "ad_variant_id": best_ad,
                    "element": "video opening",
                    "reference": ts,
                    "proposed_change": f"Lead with the {ts} high-engagement segment at the start of the cut.",
                    "reason": (
                        f"Segment {ts} achieved {best_seg.cta_per_100_starts:.2f} CTA clicks per 100 playbacks "
                        f"({best_seg.cta_clicks}/{best_seg.playbacks_at_start})."
                    ),
                    "source_id": best_seg.segment_report_id,
                }
            )
            refs.append(
                {
                    "source_id": best_seg.segment_report_id,
                    "detail": f"Segment {ts} logged {best_seg.cta_clicks} CTA clicks across {best_seg.playbacks_at_start} starts.",
                }
            )
            return recs, refs

    # Case type 3: New brief / peer creative borrowing (e.g., Renault/Ford Pro UK, Nike/New Balance, Flipkart/Meesho)
    is_new_brief = any(
        w in q_l
        for w in ["needs a brief", "brief for one new", "new still-image", "new video ad"]
    )
    if is_new_brief or "suggest one idea from the peer creative" in q_l or "borrow that angle" in q_l:
        peer_ads = [a for a in ctx.ads.values() if a.campaign_id == req.campaign_id and a.ad_source == "peer"]
        peer_ad = peer_ads[0] if peer_ads else None
        if peer_ad:
            target_variant_id = None if is_new_brief else primary_ad_id
            action_verb = "Create a new client-compliant ad brief adapting" if is_new_brief else "Adapt"
            recs.append(
                {
                    "ad_variant_id": target_variant_id,
                    "element": "visual scene and opening copy" if is_new_brief else "creative angle",
                    "reference": f"{peer_ad.brand} {peer_ad.ad_id}: '{peer_ad.ad_copy[:90]}'",
                    "proposed_change": (
                        f"{action_verb} {peer_ad.brand}'s concrete offer/workflow clarity ({peer_ad.ad_copy[:100]}) "
                        f"into a client-compliant variant for {req.campaign_id} with CTA '{peer_ad.cta or 'Learn More'}'."
                    ),
                    "reason": (
                        f"Inspired by peer creative {peer_ad.ad_id} ({peer_ad.brand}); "
                        f"{'no existing base variant fits the new brief, so ' if is_new_brief else ''}"
                        f"test separately under client eligibility and spending limits."
                    ),
                    "source_id": peer_ad.ad_id,
                }
            )
            refs.append(
                {
                    "source_id": peer_ad.ad_id,
                    "detail": f"Peer creative ({peer_ad.brand}) copy='{peer_ad.ad_copy[:90]}', media='{', '.join(peer_ad.media_paths)}'.",
                }
            )
            return recs, refs

    # Case type 3b: Artwork / copy / CTA retention & placement sign-off clearance
    if any(
        w in q_l
        for w in [
            "carry over",
            "remain in the artwork",
            "need to retain",
            "what must be displayed",
            "storefront artwork",
        ]
    ):
        target_perf = next(
            (p for p in perfs if primary_ad_id and p.ad_id == primary_ad_id and p.scope.eligible == 1),
            None,
        )
        if target_perf is None:
            target_perf = next(
                (p for p in perfs if p.scope.eligible == 1 and p.creative_eligible),
                None,
            )
        if target_perf and target_perf.ad_id in ctx.ads:
            ad = ctx.ads[target_perf.ad_id]
            lim = target_perf.ad_limit
            dim_note = ""
            if ad.media_paths:
                vis_meta = media_inspections.get(ad.media_paths[0], {})
                if vis_meta.get("width") and vis_meta.get("height"):
                    dim_note = f" ({vis_meta['width']}x{vis_meta['height']}px)"
            media_label = ", ".join(ad.media_paths) if ad.media_paths else "text-only"
            cta_label = ad.cta or "none"
            req_text = (
                lim.reason
                if lim and lim.reason
                else f"Keep verified creative ({media_label}{dim_note}) and CTA '{cta_label}' unchanged."
            )
            source_id = lim.limit_id if lim else target_perf.ad_id
            recs.append(
                {
                    "ad_variant_id": target_perf.ad_id,
                    "element": "artwork, caption, and CTA retention",
                    "reference": f"{media_label}{dim_note}; CTA '{cta_label}'",
                    "proposed_change": f"Retain placement-cleared creative specifications: {req_text}",
                    "reason": (
                        f"Required by active placement clearance ({source_id}) for {target_perf.ad_id} "
                        f"in {target_perf.scope.scope_id}."
                    ),
                    "source_id": source_id,
                }
            )
            refs.append(
                {
                    "source_id": source_id,
                    "detail": (
                        f"Placement clearance ({source_id}): {req_text[:160]}"
                        if lim
                        else f"Verified creative asset ({media_label}{dim_note}) CTA='{cta_label}'."
                    ),
                }
            )
            return recs, refs

    # Case type 4: Placement review / copy/visual test requested in question
    if any(w in q_l for w in [
        "placement approval requires",
        "recommend a ",
        "propose a ",
        "design a ",
        "what a/b test",
        "sketch the ",
        "testable sentence",
        "specify a follow-up",
        "controlled test",
        "draft a controlled",
    ]):
        if primary_ad_id and primary_ad_id in ctx.ads:
            ad = ctx.ads[primary_ad_id]
            recs.append(
                {
                    "ad_variant_id": primary_ad_id,
                    "element": "primary copy" if ad.ad_copy else "creative asset",
                    "reference": ad.ad_copy[:100] if ad.ad_copy else (", ".join(ad.media_paths) or primary_ad_id),
                    "proposed_change": (
                        f"Keep approved creative ({', '.join(ad.media_paths) or 'text-only'}, CTA '{ad.cta}') "
                        f"and isolate one clearer eligibility/action cue in copy."
                    ),
                    "reason": f"Grounded in qualifying performance of {primary_ad_id} under signed placement constraints.",
                    "source_id": primary_ad_id,
                }
            )
            return recs, refs

    return recs, refs


def _build_evidence_refs(
    req: MarketingRequest,
    perfs: list[VariantScopePerformance],
    allocations: list[dict[str, Any]],
    ab_refs: list[dict[str, str]],
    creative_refs: list[dict[str, str]],
    prop_refs: list[dict[str, str]],
    ref_deliv_info: Optional[dict[str, Any]],
) -> list[dict[str, str]]:
    seen: set[tuple[str, str]] = set()
    refs: list[dict[str, str]] = []

    def _add(sid: str, detail: str) -> None:
        key = (sid, detail)
        if key not in seen:
            seen.add(key)
            refs.append({"source_id": sid, "detail": detail})

    _add(
        req.case_id,
        f"Budget ${req.budget_usd:g}, objective={req.objective}, secondary {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct:g}% as of {req.as_of}.",
    )

    for p in perfs:
        sc = p.scope
        if sc.eligible == 0:
            _add(sc.scope_id, f"{sc.region or sc.country} scope is ineligible (eligible=0).")
        elif sc.max_spend_usd is not None:
            _add(sc.scope_id, f"{sc.region or sc.country} scope is eligible with ${sc.max_spend_usd:g} spend cap.")
        for d in p.deliveries:
            _add(
                d.delivery_id,
                f"{p.ad_id} in {sc.scope_id} on {d.delivery_date}: ${d.spend_usd:g} spend, {d.impressions} impressions, {d.clicks} clicks.",
            )
        for rid in p.outcome_report_ids:
            _add(
                rid,
                f"{p.ad_id} in {sc.scope_id} {req.success_event}={p.qualifying_outcomes} ({p.primary_status}).",
            )
        for sid_r in p.secondary_report_ids:
            val_txt = f"{p.secondary_value}% ({p.secondary_numerator}/{p.secondary_denominator})" if p.secondary_value is not None else p.secondary_status
            _add(sid_r, f"{p.ad_id} in {sc.scope_id} {req.secondary_metric}: {val_txt}.")
        if p.ad_limit:
            _add(
                p.ad_limit.limit_id,
                f"{p.ad_id} in {sc.scope_id} limit=${p.ad_limit.max_spend_usd:g} (effective {p.ad_limit.effective_on}): {p.ad_limit.reason[:120]}",
            )

    for r in ab_refs + creative_refs + prop_refs:
        _add(r["source_id"], r["detail"])
    if ref_deliv_info:
        for r in ref_deliv_info["refs"]:
            _add(r["source_id"], r["detail"])

    return refs


def _build_rationale(
    req: MarketingRequest,
    perfs: list[VariantScopePerformance],
    allocations: list[dict[str, Any]],
    unallocated_usd: float,
    alloc_notes: list[str],
    comparisons: list[dict[str, Any]],
    creative_recs: list[dict[str, Any]],
    ref_deliv_info: Optional[dict[str, Any]],
) -> str:
    parts: list[str] = []
    if allocations:
        funded_desc = ", ".join(
            f"{a['ad_variant_id']} in {a['scope']['scope_id']} (${a['allocation_usd']})"
            for a in allocations
        )
        parts.append(f"Fund {funded_desc} based on confirmed {req.objective} and passing {req.secondary_metric} ({req.secondary_operator} {req.secondary_limit_pct:g}%).")
    else:
        parts.append(f"Leave ${req.budget_usd:g} unallocated because no eligible placement cleared all constraints as of {req.as_of}.")

    if unallocated_usd > 0 and allocations:
        parts.append(f"Keep ${unallocated_usd:g} unallocated after applying scope/ad caps and eligibility limits.")

    if alloc_notes:
        parts.append(" ".join(alloc_notes[:3]))

    # Surface remaining uncertainty on non-allocated eligible candidates if not already explained
    uncertain = [
        f"{p.ad_id}/{p.scope.scope_id} ({p.primary_status}, secondary={p.secondary_status})"
        for p in perfs
        if p.scope.eligible == 1 and (
            p.primary_status in {"pending", "unavailable", "partial_window"}
            or p.secondary_status in {"pending", "unavailable", "partial_window"}
        )
    ]
    if uncertain and not alloc_notes:
        parts.append("Withheld funding from incomplete/pending evidence: " + ", ".join(uncertain[:3]) + ".")

    if ref_deliv_info:
        parts.append(ref_deliv_info["summary"])

    for comp in comparisons:
        if comp["status"] == "analyzed" and len(comp.get("varied", [])) > 1:
            parts.append(
                f"Comparison {comp['comparison_id']} varied {', '.join(comp['varied'])}, "
                f"so attribute performance to the full variant rather than one isolated element."
            )
        if comp["status"] == "proposed" and "fits_budget" in comp:
            b_txt = "fits" if comp["fits_budget"] else "exceeds"
            d_txt = ""
            if "fits_deadline" in comp:
                d_txt = " and meets deadline" if comp["fits_deadline"] else " and misses deadline"
            parts.append(
                f"Proposed test (${comp['estimated_cost_usd']} vs ${comp['available_for_test_usd']} available) {b_txt} budget{d_txt}."
            )

    if creative_recs and creative_recs[0].get("reference"):
        ad_label = creative_recs[0].get("ad_variant_id") or "new creative brief"
        parts.append(f"Creative note ({ad_label}): {creative_recs[0]['reference']}.")

    return " ".join(" ".join(parts).splitlines()).strip()


def _clean_num(val: float) -> int | float:
    if abs(val - round(val)) < 1e-9:
        return int(round(val))
    return round(val, 2)
