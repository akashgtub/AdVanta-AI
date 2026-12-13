"""Canonical evidence registry preserving exact provenance and compact packet completeness."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from models import MarketingRequest, VariantScopePerformance


def _infer_source_type(source_id: str) -> str:
    for prefix, stype in (
        ("outcome-report_", "outcome_report"),
        ("secondary-report_", "secondary_report"),
        ("ad-limit_", "ad_limit"),
        ("delivery_", "delivery_report"),
        ("ab-test_", "ab_test"),
        ("video-segment_", "video_segment"),
        ("scope_", "case_scope"),
        ("ad_", "ad_creative"),
        ("case_", "marketing_request"),
    ):
        if source_id.startswith(prefix):
            return stype
    return "campaign_record"


@dataclass
class CanonicalEvidencePacket:
    """Structured, non-truncated evidence packet with explicit provenance and omission tracking."""

    case_id: str
    evidence_records: list[dict[str, str]]
    derived_allocations: list[dict[str, Any]]
    derived_metrics: list[dict[str, Any]]
    creative_recommendations: list[dict[str, Any]]
    comparisons: list[dict[str, Any]]
    allowed_source_ids: set[str]
    omitted_records: list[str] = field(default_factory=list)
    compact_text: str = ""
    estimated_tokens: int = 0


def build_canonical_evidence_registry(
    *,
    req: MarketingRequest,
    perfs: list[VariantScopePerformance],
    allocations: list[dict[str, Any]],
    unallocated_usd: float,
    creative_recs: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    evidence_refs: list[dict[str, str]],
    intelligence_context: Optional[dict[str, Any]] = None,
    max_chars: int = 5500,
) -> CanonicalEvidencePacket:
    """Build a complete, provenance-preserving packet without silent ID truncation."""
    records: list[dict[str, str]] = []
    allowed_ids: set[str] = {req.case_id}
    for r in evidence_refs:
        sid = r.get("source_id", "")
        if not sid:
            continue
        allowed_ids.add(sid)
        records.append(
            {
                "source_id": sid,
                "source_type": _infer_source_type(sid),
                "detail": (r.get("detail") or "")[:110],
            }
        )

    perf_by_pair = {(p.ad_id, p.scope.scope_id): p for p in perfs}
    derived_allocs: list[dict[str, Any]] = []
    for a in allocations:
        aid = a["ad_variant_id"]
        sid = a["scope"]["scope_id"]
        p = perf_by_pair.get((aid, sid))
        prov = []
        if p:
            prov.extend(p.outcome_report_ids)
            prov.extend(p.secondary_report_ids)
            if p.ad_limit:
                prov.append(p.ad_limit.limit_id)
        derived_allocs.append(
            {
                "ad_variant_id": aid,
                "scope_id": sid,
                "allocation_usd": a["allocation_usd"],
                "provenance_ids": prov,
            }
        )

    derived_metrics: list[dict[str, Any]] = []
    for p in perfs:
        if p.scope.eligible != 1:
            continue
        derived_metrics.append(
            {
                "ad_variant_id": p.ad_id,
                "scope_id": p.scope.scope_id,
                "spend_usd": p.spend_usd,
                "outcomes": p.qualifying_outcomes,
                "primary": {"name": p.primary_name, "value": p.primary_value, "status": p.primary_status},
                "secondary": {
                    "name": p.secondary_name,
                    "value": p.secondary_value,
                    "status": p.secondary_status,
                    "meets_limit": p.meets_limit,
                },
            }
        )

    payload = {
        "case_id": req.case_id,
        "objective": req.objective,
        "budget_usd": req.budget_usd,
        "unallocated_budget_usd": unallocated_usd,
        "derived_allocations": derived_allocs,
        "derived_metrics": derived_metrics,
        "creative_recommendations": creative_recs,
        "comparisons": comparisons,
        "intelligence_context": intelligence_context or {},
        "evidence_records": records,
    }
    compact = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    omitted: list[str] = []
    if len(compact) > max_chars:
        # Deterministically trim verbose detail strings first, preserving ALL source_ids
        for rec in records:
            rec["detail"] = rec["detail"][:55]
        compact = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    if len(compact) > max_chars:
        # If still over budget, drop tail records explicitly and record them in omitted
        while len(compact) > max_chars and len(records) > 1:
            dropped = records.pop()
            omitted.append(dropped["source_id"])
            allowed_ids.discard(dropped["source_id"])
            compact = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)

    return CanonicalEvidencePacket(
        case_id=req.case_id,
        evidence_records=records,
        derived_allocations=derived_allocs,
        derived_metrics=derived_metrics,
        creative_recommendations=creative_recs,
        comparisons=comparisons,
        allowed_source_ids=allowed_ids,
        omitted_records=omitted,
        compact_text=compact,
        estimated_tokens=max(1, len(compact) // 4),
    )
