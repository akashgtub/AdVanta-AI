"""Campaign, channel, budget, audience, risk, confidence, and multi-alternative decision intelligence."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from models import MarketingRequest, VariantScopePerformance


class ChannelComparisonItem(BaseModel):
    scope_id: str
    ad_id: str
    platform: str
    channel: str
    audience: str
    spend_usd: float
    qualifying_outcomes: Optional[int]
    primary_value: Optional[float]
    primary_status: str
    secondary_value: Optional[float]
    secondary_status: str
    meets_limit: Optional[bool]
    efficiency_note: str


class RiskItem(BaseModel):
    risk_type: str
    severity: Literal["high", "medium", "low"]
    description: str
    mitigation: str


class DecisionAlternative(BaseModel):
    action: str
    supported_by_evidence: bool
    pros: str
    cons: str
    selected: bool


class DecisionIntelligenceBrief(BaseModel):
    case_id: str
    campaign_id: str
    budget_usd: float
    allocated_usd: float
    unallocated_usd: float
    utilization_pct: float
    calibrated_confidence: Literal["high", "medium", "low", "insufficient_evidence"]
    confidence_rationale: str
    campaign_diagnosis: str
    channel_comparisons: list[ChannelComparisonItem] = Field(default_factory=list)
    audience_summary: str
    risks: list[RiskItem] = Field(default_factory=list)
    alternatives: list[DecisionAlternative] = Field(default_factory=list)


def calibrate_evidence_confidence(
    perfs: list[VariantScopePerformance],
    allocations: list[dict[str, Any]],
) -> tuple[Literal["high", "medium", "low", "insufficient_evidence"], str]:
    """Calibrate confidence deterministically from actual evidence completeness and sample size."""
    elig = [p for p in perfs if p.scope.eligible == 1]
    if not elig:
        return "insufficient_evidence", "No eligible scope deliveries available by as_of."

    incomplete = sum(
        1
        for p in elig
        if p.primary_status in {"pending", "unavailable", "partial_window"}
        or p.secondary_status in {"pending", "unavailable", "partial_window"}
    )
    if incomplete == len(elig) and not allocations:
        return "insufficient_evidence", "All eligible scope deliveries have pending or unavailable metrics."

    min_outcomes = min(
        (p.qualifying_outcomes for p in elig if p.qualifying_outcomes is not None),
        default=0,
    )
    if incomplete > 0 or min_outcomes < 5:
        return (
            "low" if not allocations else "medium",
            f"{incomplete}/{len(elig)} eligible pairs have incomplete metrics; min observed outcomes={min_outcomes}.",
        )
    return "high", f"All {len(elig)} eligible pairs have settled primary/secondary metrics (min outcomes={min_outcomes})."


def build_decision_intelligence_brief(
    *,
    req: MarketingRequest,
    perfs: list[VariantScopePerformance],
    allocations: list[dict[str, Any]],
    unallocated_usd: float,
    comparisons: list[dict[str, Any]],
) -> DecisionIntelligenceBrief:
    """Build a structured, evidence-grounded decision intelligence brief."""
    total_alloc = round(sum(float(a.get("allocation_usd", 0.0)) for a in allocations), 2)
    util_pct = round(100.0 * total_alloc / req.budget_usd, 1) if req.budget_usd > 0 else 0.0
    conf, conf_reason = calibrate_evidence_confidence(perfs, allocations)

    elig = [p for p in perfs if p.scope.eligible == 1]
    channels: list[ChannelComparisonItem] = []
    audiences: set[str] = set()
    for p in elig:
        audiences.add(p.scope.audience)
        eff = (
            f"{p.primary_name}={p.primary_value} ({p.primary_status}), "
            f"{p.secondary_name}={p.secondary_value}% (meets_limit={p.meets_limit})"
        )
        channels.append(
            ChannelComparisonItem(
                scope_id=p.scope.scope_id,
                ad_id=p.ad_id,
                platform=p.scope.platform,
                channel=p.scope.channel,
                audience=p.scope.audience,
                spend_usd=p.spend_usd,
                qualifying_outcomes=p.qualifying_outcomes,
                primary_value=p.primary_value,
                primary_status=p.primary_status,
                secondary_value=p.secondary_value,
                secondary_status=p.secondary_status,
                meets_limit=p.meets_limit,
                efficiency_note=eff,
            )
        )

    risks: list[RiskItem] = []
    if conf in {"low", "insufficient_evidence"}:
        risks.append(
            RiskItem(
                risk_type="evidence_risk",
                severity="high" if conf == "insufficient_evidence" else "medium",
                description=conf_reason,
                mitigation="Retain unsupported budget unallocated until settlement or larger sample.",
            )
        )
    if unallocated_usd > 0 and allocations:
        risks.append(
            RiskItem(
                risk_type="budget_risk",
                severity="low",
                description=f"${unallocated_usd:g} ({100.0 - util_pct:.1f}%) remains unallocated due to scope/ad caps.",
                mitigation="Monitor cap utilization or validate new eligible inventory before expanding spend.",
            )
        )
    if any(c.get("status") == "analyzed" and len(c.get("varied", [])) > 1 for c in comparisons):
        risks.append(
            RiskItem(
                risk_type="measurement_risk",
                severity="medium",
                description="Historical A/B comparison varied multiple elements simultaneously.",
                mitigation="Attribute performance to the full variant; isolate one variable in follow-up tests.",
            )
        )

    alts = [
        DecisionAlternative(
            action="FUND_QUALIFYING_ALLOCATIONS" if allocations else "RETAIN_UNALLOCATED_BUDGET",
            supported_by_evidence=True,
            pros="Respects all primary objectives, secondary limits, and scope/ad spend caps.",
            cons="Leaves unsupported or cap-constrained budget unallocated." if unallocated_usd > 0 else "Full budget committed.",
            selected=True,
        ),
        DecisionAlternative(
            action="COLLECT_MORE_EVIDENCE",
            supported_by_evidence=conf in {"low", "insufficient_evidence"},
            pros="Reduces uncertainty on pending or low-sample placements.",
            cons="Delays immediate deployment of unallocated funds.",
            selected=(not allocations and conf == "insufficient_evidence"),
        ),
    ]

    diag = (
        f"Allocated ${total_alloc:g}/${req.budget_usd:g} ({util_pct:.1f}% utilization) across "
        f"{len(allocations)} placement(s); {len(elig)} eligible scope-ad pair(s) evaluated."
    )
    aud_summary = (
        f"Observed eligible audience segments: {', '.join(sorted(audiences))}."
        if audiences
        else "No eligible audience segment deliveries observed by as_of."
    )

    return DecisionIntelligenceBrief(
        case_id=req.case_id,
        campaign_id=req.campaign_id,
        budget_usd=req.budget_usd,
        allocated_usd=total_alloc,
        unallocated_usd=unallocated_usd,
        utilization_pct=util_pct,
        calibrated_confidence=conf,
        confidence_rationale=conf_reason,
        campaign_diagnosis=diag,
        channel_comparisons=channels,
        audience_summary=aud_summary,
        risks=risks,
        alternatives=alts,
    )
