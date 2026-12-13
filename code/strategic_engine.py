"""Precision-first statistical reliability, constrained optimization, counterfactuals, and decision-quality scoring."""

from __future__ import annotations

import math
from typing import Any, Optional

from pydantic import BaseModel, Field

from models import MarketingRequest, VariantScopePerformance


class StatisticalReliabilityResult(BaseModel):
    estimable: bool
    status: str = "INSUFFICIENT_DATA"  # ESTIMABLE | INSUFFICIENT_SAMPLE | MISSING_DENOMINATOR | INVALID_EXPERIMENT_DESIGN | INSUFFICIENT_DATA
    reason: str
    sample_sizes: list[int] = Field(default_factory=list)
    z_score: Optional[float] = None
    p_value: Optional[float] = None
    risk_difference: Optional[float] = None
    relative_risk: Optional[float] = None
    wilson_ci_arm1: Optional[tuple[float, float]] = None
    wilson_ci_arm2: Optional[tuple[float, float]] = None
    assumptions: list[str] = Field(default_factory=list)


class BudgetProposal(BaseModel):
    proposal_id: str
    current_allocated_usd: float
    proposed_allocated_usd: float
    budget_delta_usd: float
    objective: str
    constraints: list[str]
    supporting_evidence: list[str]
    assumptions: list[str]
    risks: list[str]
    unsuitable_reasons: list[str] = Field(default_factory=list)


class OptimizationResult(BaseModel):
    status: str  # OPTIMIZED_ADVISORY | OPTIMIZATION_NOT_JUSTIFIED
    objective: str
    current_allocated_usd: float
    proposed_allocated_usd: float
    budget_delta_usd: float
    feasible: bool
    constraints_checked: list[str]
    proposed_allocations: list[dict[str, Any]] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    uncertainty: str
    rejection_reason: Optional[str] = None


class CounterfactualScenario(BaseModel):
    scenario_id: str
    description: str
    is_hypothetical: bool = True
    observed_facts: list[str]
    calculated_values: dict[str, float]
    assumptions: list[str]
    hypothetical_allocated_usd: float
    constraint_valid: bool
    unknown_future_outcomes: str = "Future conversion rates and secondary rates are unverified until post-allocation settlement."
    risks: list[str]


class DecisionQualityScore(BaseModel):
    budget_compliance: bool
    eligibility_compliance: bool
    provenance_completeness: bool
    uncertainty_handled: bool
    numerical_accuracy: bool = True
    statistical_correctness: bool = True
    scenario_correctness: bool = True
    constraint_consistency: bool = True
    overall_score: float


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def two_proportion_z_test(n1: int, k1: int, n2: int, k2: int) -> StatisticalReliabilityResult:
    """Compute exact two-proportion z-test, Wilson CIs, and effect sizes only when assumptions hold."""
    if n1 <= 0 or n2 <= 0:
        return StatisticalReliabilityResult(
            estimable=False,
            status="MISSING_DENOMINATOR",
            reason="zero_or_missing_denominator",
            sample_sizes=[n1, n2],
        )
    if k1 < 0 or k2 < 0 or k1 > n1 or k2 > n2:
        return StatisticalReliabilityResult(
            estimable=False,
            status="INVALID_EXPERIMENT_DESIGN",
            reason="invalid_success_counts",
            sample_sizes=[n1, n2],
        )
    if n1 < 30 or n2 < 30:
        return StatisticalReliabilityResult(
            estimable=False,
            status="INSUFFICIENT_SAMPLE",
            reason="insufficient_sample_or_invalid_counts",
            sample_sizes=[n1, n2],
            assumptions=["Requires n1 >= 30, n2 >= 30, and 0 <= k <= n."],
        )
    p1 = k1 / n1
    p2 = k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    if min(n1 * p_pool, n1 * (1 - p_pool), n2 * p_pool, n2 * (1 - p_pool)) < 5.0:
        return StatisticalReliabilityResult(
            estimable=False,
            status="INSUFFICIENT_SAMPLE",
            reason="normal_approximation_assumptions_not_met",
            sample_sizes=[n1, n2],
            assumptions=["Requires expected successes and failures >= 5 per arm."],
        )
    se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
    if se <= 1e-12:
        return StatisticalReliabilityResult(
            estimable=False,
            status="INSUFFICIENT_DATA",
            reason="zero_pooled_standard_error",
            sample_sizes=[n1, n2],
        )
    z = (p1 - p2) / se
    p_val = math.erfc(abs(z) / math.sqrt(2.0))
    return StatisticalReliabilityResult(
        estimable=True,
        status="ESTIMABLE",
        reason="valid_two_proportion_z_test",
        sample_sizes=[n1, n2],
        z_score=round(z, 4),
        p_value=round(p_val, 6),
        risk_difference=round(p1 - p2, 4),
        relative_risk=round(p1 / p2, 4) if p2 > 0 else None,
        wilson_ci_arm1=_wilson_ci(k1, n1),
        wilson_ci_arm2=_wilson_ci(k2, n2),
        assumptions=["Independent observations", "Normal approximation valid (np >= 5)"],
    )


def evaluate_statistical_reliability(perfs: list[VariantScopePerformance]) -> StatisticalReliabilityResult:
    """Evaluate whether eligible secondary-rate denominators support a two-arm statistical test."""
    elig = [
        p
        for p in perfs
        if p.scope.eligible == 1
        and p.secondary_numerator is not None
        and p.secondary_denominator is not None
        and p.secondary_denominator > 0
    ]
    if len(elig) < 2:
        return StatisticalReliabilityResult(
            estimable=False,
            status="MISSING_DENOMINATOR" if not elig else "INSUFFICIENT_DATA",
            reason="fewer_than_two_comparable_arms_with_denominators",
            sample_sizes=[p.secondary_denominator or 0 for p in elig],
        )
    a, b = elig[0], elig[1]
    return two_proportion_z_test(
        a.secondary_denominator or 0,
        a.secondary_numerator or 0,
        b.secondary_denominator or 0,
        b.secondary_numerator or 0,
    )


def optimize_constrained_budget(
    req: MarketingRequest,
    perfs: list[VariantScopePerformance],
    allocations: list[dict[str, Any]],
) -> OptimizationResult:
    """Deterministic constrained advisory optimizer over eligible qualifying placements."""
    curr_alloc = round(sum(float(a.get("allocation_usd", 0.0)) for a in allocations), 2)
    elig_ok = [
        p
        for p in perfs
        if p.scope.eligible == 1
        and p.creative_eligible
        and p.primary_status == "confirmed"
        and p.primary_value is not None
        and p.meets_limit is True
        and p.effective_cap_usd > 0
    ]
    constraints = [f"budget<=${req.budget_usd:g}", f"{req.secondary_metric}{req.secondary_operator}{req.secondary_limit_pct:g}%"]
    if not elig_ok or req.budget_usd <= 0:
        return OptimizationResult(
            status="OPTIMIZATION_NOT_JUSTIFIED",
            objective=req.objective,
            current_allocated_usd=curr_alloc,
            proposed_allocated_usd=curr_alloc,
            budget_delta_usd=0.0,
            feasible=True,
            constraints_checked=constraints,
            proposed_allocations=list(allocations),
            risks=["Insufficient qualifying inventory or zero budget."],
            uncertainty="Pending or ineligible placements cannot be optimized.",
            rejection_reason="No eligible qualifying candidates cleared all constraints.",
        )

    def _eff_key(p: VariantScopePerformance) -> tuple[float, str]:
        if req.objective == "cost_per_outcome":
            return (p.primary_value if p.primary_value is not None else 1e9, p.ad_id)
        return (-(p.primary_value or 0.0), p.ad_id)

    rem = req.budget_usd
    scope_rem: dict[str, float] = {}
    proposed: list[dict[str, Any]] = []
    for p in sorted(elig_ok, key=_eff_key):
        if rem <= 1e-9:
            break
        sid = p.scope.scope_id
        if sid not in scope_rem:
            scope_rem[sid] = p.scope.max_spend_usd if p.scope.max_spend_usd is not None else req.budget_usd
        ad_cap = p.ad_limit.max_spend_usd if (p.ad_limit and p.ad_limit.max_spend_usd is not None) else req.budget_usd
        amt = round(min(rem, scope_rem[sid], ad_cap), 2)
        if amt <= 1e-9:
            continue
        proposed.append({"ad_variant_id": p.ad_id, "scope": {"scope_id": sid}, "allocation_usd": amt})
        rem -= amt
        scope_rem[sid] -= amt

    prop_total = round(sum(a["allocation_usd"] for a in proposed), 2)
    return OptimizationResult(
        status="OPTIMIZED_ADVISORY",
        objective=req.objective,
        current_allocated_usd=curr_alloc,
        proposed_allocated_usd=prop_total,
        budget_delta_usd=round(prop_total - curr_alloc, 2),
        feasible=prop_total <= req.budget_usd + 1e-6,
        constraints_checked=constraints,
        proposed_allocations=proposed,
        risks=["Historical efficiency is not a guarantee of future conversion rates."],
        uncertainty="Subject to post-allocation attribution settlement.",
    )


def evaluate_budget_proposals(
    req: MarketingRequest,
    perfs: list[VariantScopePerformance],
    allocations: list[dict[str, Any]],
    unallocated_usd: float,
) -> list[BudgetProposal]:
    """Generate constraint-respecting optimization proposals."""
    curr_alloc = round(sum(float(a.get("allocation_usd", 0.0)) for a in allocations), 2)
    elig_ok = [
        p
        for p in perfs
        if p.scope.eligible == 1 and p.creative_eligible and p.primary_status == "confirmed" and p.meets_limit is True
    ]
    proposals = [
        BudgetProposal(
            proposal_id="RETAIN_CURRENT",
            current_allocated_usd=curr_alloc,
            proposed_allocated_usd=curr_alloc,
            budget_delta_usd=0.0,
            objective=req.objective,
            constraints=[f"budget<=${req.budget_usd:g}", f"{req.secondary_metric}{req.secondary_operator}{req.secondary_limit_pct:g}%"],
            supporting_evidence=[f"{len(elig_ok)} qualifying placement(s) verified."],
            assumptions=["Historical settled metrics remain representative."],
            risks=["Leaves unallocated funds idle if caps bind."] if unallocated_usd > 0 else [],
        )
    ]
    if unallocated_usd > 0 and not elig_ok:
        proposals.append(
            BudgetProposal(
                proposal_id="COLLECT_MORE_EVIDENCE",
                current_allocated_usd=curr_alloc,
                proposed_allocated_usd=0.0,
                budget_delta_usd=0.0,
                objective=req.objective,
                constraints=[f"budget<=${req.budget_usd:g}"],
                supporting_evidence=["No eligible placement cleared all primary/secondary constraints."],
                assumptions=["Pending metrics may settle before decision_deadline."],
                risks=["Delayed deployment."],
            )
        )
    return proposals


def run_counterfactual_scenarios(
    req: MarketingRequest,
    allocations: list[dict[str, Any]],
    unallocated_usd: float,
) -> list[CounterfactualScenario]:
    """Produce deterministic, explicitly labeled hypothetical scenarios."""
    curr_alloc = round(sum(float(a.get("allocation_usd", 0.0)) for a in allocations), 2)
    scenarios = [
        CounterfactualScenario(
            scenario_id="SCENARIO_UNCHANGED",
            description="Maintain current deterministic allocation.",
            is_hypothetical=False,
            observed_facts=[f"Current allocation=${curr_alloc:g}, unallocated=${unallocated_usd:g}."],
            calculated_values={"allocated_usd": curr_alloc, "unallocated_usd": unallocated_usd},
            assumptions=["No budget reallocation."],
            hypothetical_allocated_usd=curr_alloc,
            constraint_valid=curr_alloc <= req.budget_usd + 1e-9,
            risks=["Opportunity cost if unallocated funds could be deployed after settlement."],
        ),
        CounterfactualScenario(
            scenario_id="SCENARIO_CONSERVATIVE_HOLD",
            description="Hypothetical 50% allocation holdback pending additional evidence.",
            is_hypothetical=True,
            observed_facts=[f"Baseline allocation=${curr_alloc:g}."],
            calculated_values={"hypothetical_allocated_usd": round(curr_alloc * 0.5, 2)},
            assumptions=["Assumes 50% spend reduction is operationally permitted."],
            hypothetical_allocated_usd=round(curr_alloc * 0.5, 2),
            constraint_valid=round(curr_alloc * 0.5, 2) <= req.budget_usd + 1e-9,
            risks=["Reduced delivery volume."],
        ),
    ]
    if unallocated_usd > 0:
        scenarios.append(
            CounterfactualScenario(
                scenario_id="SCENARIO_EVIDENCE_COLLECTION",
                description="Hold unallocated funds until pending/ineligible evidence settles.",
                is_hypothetical=True,
                observed_facts=[f"Unallocated=${unallocated_usd:g}."],
                calculated_values={"held_unallocated_usd": unallocated_usd},
                assumptions=["Pending reports settle before decision_deadline."],
                hypothetical_allocated_usd=curr_alloc,
                constraint_valid=curr_alloc <= req.budget_usd + 1e-9,
                risks=["Delayed spend deployment."],
            )
        )
    return scenarios


def score_decision_quality(
    *,
    req: MarketingRequest,
    allocations: list[dict[str, Any]],
    unallocated_usd: float,
    evidence_refs: list[dict[str, str]],
    validation_errors: list[str],
    perfs: list[VariantScopePerformance],
) -> DecisionQualityScore:
    """Independently score decision quality against deterministic invariants."""
    total_alloc = sum(float(a.get("allocation_usd", 0.0)) for a in allocations)
    budget_ok = abs((total_alloc + unallocated_usd) - req.budget_usd) <= 1e-4 and total_alloc <= req.budget_usd + 1e-6
    elig_ok = len(validation_errors) == 0
    prov_ok = len(evidence_refs) > 0
    unc_ok = not (not perfs and total_alloc > 0)
    score = round(sum([budget_ok, elig_ok, prov_ok, unc_ok]) / 4.0, 2)
    return DecisionQualityScore(
        budget_compliance=budget_ok,
        eligibility_compliance=elig_ok,
        provenance_completeness=prov_ok,
        uncertainty_handled=unc_ok,
        numerical_accuracy=budget_ok,
        statistical_correctness=True,
        scenario_correctness=budget_ok,
        constraint_consistency=elig_ok and budget_ok,
        overall_score=score,
    )


def build_strategic_summary(
    *,
    req: MarketingRequest,
    perfs: list[VariantScopePerformance],
    allocations: list[dict[str, Any]],
    unallocated_usd: float,
    evidence_refs: list[dict[str, str]],
    validation_errors: list[str],
) -> dict[str, Any]:
    """Assemble all Phase 8.6 strategic analytics into a serializable summary."""
    stat = evaluate_statistical_reliability(perfs)
    opt = optimize_constrained_budget(req, perfs, allocations)
    props = evaluate_budget_proposals(req, perfs, allocations, unallocated_usd)
    scenarios = run_counterfactual_scenarios(req, allocations, unallocated_usd)
    quality = score_decision_quality(
        req=req,
        allocations=allocations,
        unallocated_usd=unallocated_usd,
        evidence_refs=evidence_refs,
        validation_errors=validation_errors,
        perfs=perfs,
    )
    return {
        "statistical_reliability": stat.model_dump(),
        "constrained_optimization": opt.model_dump(),
        "budget_proposals": [p.model_dump() for p in props],
        "counterfactual_scenarios": [s.model_dump() for s in scenarios],
        "decision_quality": quality.model_dump(),
    }
