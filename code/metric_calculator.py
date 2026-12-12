"""Metric calculation, secondary constraint checks, and financial/block projections."""

from __future__ import annotations

import math
import re
from typing import Optional

from context_loader import DatasetContext
from creative_catalog import evaluate_creative_eligibility
from evidence_resolver import (
    get_deliveries_for_scopes,
    get_latest_ad_limits,
    get_latest_outcome_reports,
    get_latest_secondary_reports,
)
from models import (
    AdLimitRecord,
    DeliveryRecord,
    MarketingRequest,
    OutcomeReportRecord,
    ScopeRecord,
    SecondaryReportRecord,
    VariantScopePerformance,
)
from policies import evaluate_secondary_operator


def parse_question_contributions(question: str) -> dict[str, float]:
    """Extract per-ad signed contribution terms stated directly in the question text."""
    out: dict[str, float] = {}
    # e.g., "$22 per qualifying unit for ad_09 and $25 for ad_11"
    for m in re.finditer(r"\$([0-9]+(?:\.[0-9]+)?)\s+(?:per\s+[^.]*?\s+)?for\s+(ad_[0-9]+)", question, re.I):
        out[m.group(2)] = float(m.group(1))
    # e.g., "ad_09 ($22) ... ad_11 ($25)"
    for m in re.finditer(r"(ad_[0-9]+)[^.\n]{0,40}\$([0-9]+(?:\.[0-9]+)?)", question, re.I):
        out.setdefault(m.group(1), float(m.group(2)))
    return out


def compute_case_performances(
    ctx: DatasetContext,
    req: MarketingRequest,
    scopes: list[ScopeRecord],
    preloaded_deliveries: Optional[list[DeliveryRecord]] = None,
    preloaded_outcomes: Optional[dict[tuple[str, str], OutcomeReportRecord]] = None,
    preloaded_secondary: Optional[dict[tuple[str, str], SecondaryReportRecord]] = None,
    preloaded_limits: Optional[dict[tuple[str, str], AdLimitRecord]] = None,
) -> list[VariantScopePerformance]:
    """Build performance metrics for every (ad_id, scope_id) delivered by as_of."""
    scope_by_id = {s.scope_id: s for s in scopes}
    scope_ids = [s.scope_id for s in scopes]
    deliveries = (
        preloaded_deliveries
        if preloaded_deliveries is not None
        else get_deliveries_for_scopes(ctx, scope_ids, req.as_of)
    )
    deliv_ids = [d.delivery_id for d in deliveries]

    outcome_map = (
        preloaded_outcomes
        if preloaded_outcomes is not None
        else get_latest_outcome_reports(ctx, deliv_ids, req.as_of)
    )
    sec_map = (
        preloaded_secondary
        if preloaded_secondary is not None
        else get_latest_secondary_reports(ctx, deliv_ids, req.as_of)
    )
    limit_map = (
        preloaded_limits
        if preloaded_limits is not None
        else get_latest_ad_limits(ctx, scope_ids, req.as_of)
    )
    q_contribs = parse_question_contributions(req.question)
    is_full_budget_alt = "reservations are full-budget alternatives" in req.question.lower()

    # Group deliveries by (ad_id, scope_id) so multi-delivery pairs aggregate cleanly
    grouped: dict[tuple[str, str], list[DeliveryRecord]] = {}
    for d in deliveries:
        grouped.setdefault((d.ad_id, d.scope_id), []).append(d)

    results: list[VariantScopePerformance] = []
    for (ad_id, scope_id), dlist in sorted(grouped.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        scope = scope_by_id[scope_id]
        ad = ctx.ads[ad_id]
        total_spend = sum(d.spend_usd for d in dlist)
        ad_lim = limit_map.get((scope_id, ad_id))

        # Gather outcome reports matching success_event and funnel reports
        out_recs: list[OutcomeReportRecord] = []
        funnel_recs: list[OutcomeReportRecord] = []
        for d in dlist:
            rec = outcome_map.get((d.delivery_id, req.success_event))
            if rec is not None:
                out_recs.append(rec)
            # also collect any funnel reports on this delivery
            for (did, ev), orec in outcome_map.items():
                if did == d.delivery_id and orec.stage == "funnel":
                    funnel_recs.append(orec)

        # Gather secondary reports matching secondary_metric
        sec_recs: list[SecondaryReportRecord] = []
        for d in dlist:
            srec = sec_map.get((d.delivery_id, req.secondary_metric))
            if srec is not None:
                sec_recs.append(srec)

        # Determine qualifying_outcomes and primary status
        qualifying_outcomes: Optional[int]
        primary_status: str
        primary_settles_on: Optional[str] = None
        if not out_recs:
            qualifying_outcomes = None
            primary_status = "unavailable"
        elif any(r.count is None for r in out_recs):
            qualifying_outcomes = None
            primary_status = "pending"
            settles = [r.settles_on for r in out_recs if r.settles_on]
            primary_settles_on = max(settles) if settles else None
        else:
            qualifying_outcomes = sum(r.count for r in out_recs if r.count is not None)
            if any(r.measurement_definition and "partial" in r.measurement_definition.lower() for r in out_recs):
                primary_status = "partial_window"
            else:
                primary_status = "confirmed"

        # Compute primary value & unit
        primary_value, primary_unit = _compute_primary_metric(
            req=req,
            ad_id=ad_id,
            spend_usd=total_spend,
            qualifying_outcomes=qualifying_outcomes,
            primary_status=primary_status,
            ad_lim=ad_lim,
            q_contribs=q_contribs,
        )
        if primary_value is None and primary_status == "confirmed" and req.objective == "cost_per_outcome":
            # Confirmed zero outcomes -> cost per outcome is unavailable (cannot divide by 0)
            primary_status = "unavailable"
        if total_spend < 0:
            # Invalid negative historical spend must not be treated as valid performance
            primary_status = "unavailable"
            primary_value = None

        # Determine secondary metric value, status, and meets_limit
        sec_val: Optional[float] = None
        sec_num: Optional[int] = None
        sec_den: Optional[int] = None
        sec_status: str
        meets_limit: Optional[bool] = None
        sec_settles_on: Optional[str] = None

        if not sec_recs:
            sec_status = "unavailable"
        elif any(r.numerator is None or r.denominator is None for r in sec_recs):
            sec_status = "pending"
            settles = [r.settles_on for r in sec_recs if r.settles_on]
            sec_settles_on = max(settles) if settles else None
        else:
            sec_num = sum(r.numerator for r in sec_recs if r.numerator is not None)
            sec_den = sum(r.denominator for r in sec_recs if r.denominator is not None)
            if sec_den == 0:
                sec_status = "unavailable"
            else:
                sec_val = round((sec_num / sec_den) * 100.0, 2)
                sec_status = "confirmed"
                if req.secondary_operator in {"<=", "<", ">=", ">"}:
                    meets_limit = evaluate_secondary_operator(
                        sec_val, req.secondary_operator, req.secondary_limit_pct
                    )

        # Creative eligibility check (signed trafficking handoff, placement approval, 0 cap)
        creative_ok, creative_disq = evaluate_creative_eligibility(ad, ad_lim, req.question)

        # Effective spend cap for this (ad, scope)
        eff_cap = _compute_effective_cap(scope, ad_lim, req.budget_usd)

        # Block projection for indivisible full-budget alternatives or block quotes
        is_indiv = bool(ad_lim and ad_lim.is_indivisible_block) or is_full_budget_alt
        proj_outcomes: Optional[int] = None
        proj_net_val: Optional[float] = None
        if is_indiv and qualifying_outcomes is not None and total_spend > 0:
            block_price = ad_lim.max_spend_usd if (ad_lim and ad_lim.max_spend_usd is not None) else req.budget_usd
            if block_price > 0:
                proj_outcomes = math.floor(block_price * (qualifying_outcomes / total_spend))
                if req.objective == "net_value":
                    unit_val = _resolve_unit_value(req, ad_id, ad_lim, q_contribs)
                    inc = req.incentive_cost_usd or 0.0
                    if unit_val is not None:
                        proj_net_val = round(proj_outcomes * (unit_val - inc) - block_price, 2)

        results.append(
            VariantScopePerformance(
                ad_id=ad_id,
                scope=scope,
                ad=ad,
                deliveries=dlist,
                spend_usd=total_spend,
                qualifying_outcomes=qualifying_outcomes,
                primary_name=req.objective,
                primary_value=primary_value,
                primary_unit=primary_unit,
                primary_status=primary_status,
                secondary_name=req.secondary_metric,
                secondary_value=sec_val,
                secondary_numerator=sec_num,
                secondary_denominator=sec_den,
                secondary_status=sec_status,
                secondary_operator=req.secondary_operator,
                secondary_limit=req.secondary_limit_pct,
                meets_limit=meets_limit,
                secondary_settles_on=sec_settles_on,
                primary_settles_on=primary_settles_on,
                ad_limit=ad_lim,
                creative_eligible=creative_ok,
                creative_disqualification_reason=creative_disq,
                effective_cap_usd=eff_cap,
                is_indivisible_block=is_indiv,
                projected_outcomes=proj_outcomes,
                projected_net_value_usd=proj_net_val,
                outcome_report_ids=[r.report_id for r in out_recs],
                secondary_report_ids=[r.report_id for r in sec_recs],
                funnel_reports=funnel_recs,
            )
        )
    return results


def _resolve_unit_value(
    req: MarketingRequest,
    ad_id: str,
    ad_lim: Optional[AdLimitRecord],
    q_contribs: dict[str, float],
) -> Optional[float]:
    if req.outcome_value_usd is not None:
        return req.outcome_value_usd
    if ad_lim and ad_lim.signed_contribution_usd is not None:
        return ad_lim.signed_contribution_usd
    if ad_id in q_contribs:
        return q_contribs[ad_id]
    return None


def _compute_primary_metric(
    req: MarketingRequest,
    ad_id: str,
    spend_usd: float,
    qualifying_outcomes: Optional[int],
    primary_status: str,
    ad_lim: Optional[AdLimitRecord],
    q_contribs: dict[str, float],
) -> tuple[Optional[float], str]:
    obj = req.objective
    if obj == "cost_per_outcome":
        if qualifying_outcomes is None or qualifying_outcomes <= 0:
            return None, "USD"
        return round(spend_usd / qualifying_outcomes, 2), "USD"
    if obj == "max_confirmed_outcomes":
        return (float(qualifying_outcomes) if qualifying_outcomes is not None else None), "count"
    if obj == "net_value":
        if qualifying_outcomes is None:
            return None, "USD"
        unit_val = _resolve_unit_value(req, ad_id, ad_lim, q_contribs)
        inc = req.incentive_cost_usd or 0.0
        if unit_val is None:
            return None, "USD"
        return round(qualifying_outcomes * (unit_val - inc) - spend_usd, 2), "USD"
    return None, "USD"


def _compute_effective_cap(
    scope: ScopeRecord, ad_lim: Optional[AdLimitRecord], request_budget: float
) -> float:
    if scope.eligible != 1:
        return 0.0
    caps = [request_budget]
    if scope.max_spend_usd is not None:
        caps.append(scope.max_spend_usd)
    if ad_lim is not None and ad_lim.max_spend_usd is not None:
        caps.append(ad_lim.max_spend_usd)
    return max(0.0, min(caps))
