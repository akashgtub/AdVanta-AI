"""Semantic, provenance-aware, and numerical reasoning validator with structured diagnostics."""

from __future__ import annotations

import re
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class AcceptanceStatus(str, Enum):
    ACCEPTED = "ACCEPTED"
    ACCEPTED_WITH_WARNINGS = "ACCEPTED_WITH_WARNINGS"
    ACCEPTED_WITH_LOW_CONFIDENCE = "ACCEPTED_WITH_LOW_CONFIDENCE"
    REJECTED_INVALID_SCHEMA = "REJECTED_INVALID_SCHEMA"
    REJECTED_INVALID_IDENTIFIER = "REJECTED_INVALID_IDENTIFIER"
    REJECTED_BROKEN_PROVENANCE = "REJECTED_BROKEN_PROVENANCE"
    REJECTED_NUMERICAL_ERROR = "REJECTED_NUMERICAL_ERROR"
    REJECTED_CONTRADICTION = "REJECTED_CONTRADICTION"
    REJECTED_POLICY_VIOLATION = "REJECTED_POLICY_VIOLATION"


class ClaimCategory(str, Enum):
    OBSERVED_FACT = "OBSERVED_FACT"
    DERIVED_VALUE = "DERIVED_VALUE"
    INTERPRETATION = "INTERPRETATION"
    HYPOTHESIS = "HYPOTHESIS"
    RECOMMENDATION = "RECOMMENDATION"


class ValidationDiagnostic(BaseModel):
    case_id: str
    report_field: str
    claim_category: ClaimCategory
    identifier: Optional[str] = None
    identifier_category: Optional[str] = None
    actual_value: Optional[str] = None
    expected_value: Optional[str] = None
    result: str  # PASS | WARNING | REJECTED
    severity: str  # info | warning | error
    explanation: str
    recovery_recommendation: str = "Preserve deterministic baseline output."


class ValidationOutcome(BaseModel):
    status: AcceptanceStatus
    accepted: bool
    diagnostics: list[ValidationDiagnostic] = Field(default_factory=list)


_ID_PAT = re.compile(
    r"\b(?:ad|scope|delivery|outcome-report|secondary-report|ad-limit|ab-test|video-segment|case)_[0-9]+\b",
    re.IGNORECASE,
)
_NUM_PAT = re.compile(r"[0-9]+(?:\.[0-9]+)?")


def compute_valid_derived_numbers(
    *,
    budget_usd: float,
    unallocated_usd: float,
    allocations: list[dict[str, Any]],
    derived_metrics: list[dict[str, Any]],
) -> list[float]:
    """Compute legitimate derived values (totals, utilization %, CPO, rates) from packet inputs."""
    derived: list[float] = []
    total_alloc = sum(float(a.get("allocation_usd", 0.0)) for a in allocations)
    derived.append(total_alloc)
    if budget_usd > 0:
        derived.append(round(100.0 * total_alloc / budget_usd, 2))
        derived.append(round(100.0 * unallocated_usd / budget_usd, 2))
    total_spend = 0.0
    total_outcomes = 0
    for m in derived_metrics:
        sp = float(m.get("spend_usd") or 0.0)
        total_spend += sp
        out = m.get("outcomes")
        if isinstance(out, (int, float)) and out is not None:
            total_outcomes += int(out)
            if out > 0 and sp >= 0:
                derived.append(round(sp / out, 2))
    derived.append(round(total_spend, 2))
    if total_outcomes > 0:
        derived.append(float(total_outcomes))
        derived.append(round(total_spend / total_outcomes, 2))
    return derived


def _number_is_supported(num_str: str, allowed_context: str, derived_nums: list[float]) -> bool:
    if num_str in {"1", "2"}:
        return True
    if num_str in set(_NUM_PAT.findall(allowed_context)):
        return True
    try:
        val = float(num_str)
    except ValueError:
        return False
    for d in derived_nums:
        if abs(val - d) <= max(0.05, 0.005 * abs(d)):
            return True
    return False


def validate_reasoning_report(
    *,
    case_id: str,
    report: Any,
    allowed_context: str,
    evidence_ids: set[str],
    allocation_ids: set[str],
    metric_ids: set[str],
    provenance_map: dict[str, list[str]],
    allocations: list[dict[str, Any]],
    has_incomplete_evidence: bool,
    budget_usd: float = 0.0,
    unallocated_usd: float = 0.0,
    derived_metrics: Optional[list[dict[str, Any]]] = None,
) -> ValidationOutcome:
    """Validate structured reasoning across evidence, allocation, metric, provenance, and math."""
    diagnostics: list[ValidationDiagnostic] = []
    all_valid_ids = evidence_ids | allocation_ids | metric_ids

    # 1. Validate cited_source_ids against evidence, allocation, and metric registries
    for sid in getattr(report, "cited_source_ids", []):
        if sid not in all_valid_ids:
            diagnostics.append(
                ValidationDiagnostic(
                    case_id=case_id,
                    report_field="cited_source_ids",
                    claim_category=ClaimCategory.OBSERVED_FACT,
                    identifier=sid,
                    identifier_category="unknown",
                    actual_value=sid,
                    expected_value="ID in evidence_records, derived_allocations, or derived_metrics",
                    result="REJECTED",
                    severity="error",
                    explanation=f"Identifier '{sid}' does not exist in evidence, allocation, or metric registries.",
                )
            )
            return ValidationOutcome(
                status=AcceptanceStatus.REJECTED_INVALID_IDENTIFIER,
                accepted=False,
                diagnostics=diagnostics,
            )

    # 2. Verify provenance links for derived allocations
    for alloc_id, prov_ids in provenance_map.items():
        if not prov_ids and allocations:
            diagnostics.append(
                ValidationDiagnostic(
                    case_id=case_id,
                    report_field="provenance_ids",
                    claim_category=ClaimCategory.DERIVED_VALUE,
                    identifier=alloc_id,
                    identifier_category="allocation",
                    actual_value="[]",
                    expected_value="non-empty provenance_ids",
                    result="WARNING",
                    severity="warning",
                    explanation=f"Allocation '{alloc_id}' has empty provenance_ids.",
                )
            )
        for pid in prov_ids:
            if pid not in evidence_ids:
                diagnostics.append(
                    ValidationDiagnostic(
                        case_id=case_id,
                        report_field="provenance_ids",
                        claim_category=ClaimCategory.DERIVED_VALUE,
                        identifier=pid,
                        identifier_category="provenance",
                        actual_value=pid,
                        expected_value="ID in evidence_records",
                        result="REJECTED",
                        severity="error",
                        explanation=f"Broken provenance link '{pid}' for allocation '{alloc_id}'.",
                    )
                )
                return ValidationOutcome(
                    status=AcceptanceStatus.REJECTED_BROKEN_PROVENANCE,
                    accepted=False,
                    diagnostics=diagnostics,
                )

    # 3. Validate prose identifiers & derived numerical values
    combined_text = " ".join(
        [
            *getattr(report, "verified_facts", []),
            *getattr(report, "historical_observations", []),
            *getattr(report, "inferences", []),
            *getattr(report, "missing_or_conflicting", []),
            getattr(report, "creative_guidance", None) or "",
            getattr(report, "rationale_synthesis", ""),
        ]
    )
    allowed_prose_ids = set(_ID_PAT.findall(allowed_context)) | all_valid_ids
    for gid in _ID_PAT.findall(combined_text):
        if gid not in allowed_prose_ids:
            diagnostics.append(
                ValidationDiagnostic(
                    case_id=case_id,
                    report_field="prose",
                    claim_category=ClaimCategory.OBSERVED_FACT,
                    identifier=gid,
                    identifier_category="unknown",
                    actual_value=gid,
                    expected_value="ID in supplied context",
                    result="REJECTED",
                    severity="error",
                    explanation=f"Prose cites unrecognized identifier '{gid}'.",
                )
            )
            return ValidationOutcome(
                status=AcceptanceStatus.REJECTED_INVALID_IDENTIFIER,
                accepted=False,
                diagnostics=diagnostics,
            )

    derived_nums = compute_valid_derived_numbers(
        budget_usd=budget_usd,
        unallocated_usd=unallocated_usd,
        allocations=allocations,
        derived_metrics=derived_metrics or [],
    )
    text_without_ids = _ID_PAT.sub(" ", combined_text)
    for num in _NUM_PAT.findall(text_without_ids):
        if not _number_is_supported(num, allowed_context, derived_nums):
            diagnostics.append(
                ValidationDiagnostic(
                    case_id=case_id,
                    report_field="prose",
                    claim_category=ClaimCategory.DERIVED_VALUE,
                    actual_value=num,
                    expected_value="exact packet value or reproducible derived metric",
                    result="REJECTED",
                    severity="error",
                    explanation=f"Number '{num}' is neither in the evidence packet nor reproducible from its inputs.",
                )
            )
            return ValidationOutcome(
                status=AcceptanceStatus.REJECTED_NUMERICAL_ERROR,
                accepted=False,
                diagnostics=diagnostics,
            )

    # 4. Contradiction checks
    synth_l = (getattr(report, "rationale_synthesis", "") or "").lower()
    if not allocations and re.search(r"\b(?:fund|allocate\s+to)\s+ad_[0-9]+\b", synth_l):
        diagnostics.append(
            ValidationDiagnostic(
                case_id=case_id,
                report_field="rationale_synthesis",
                claim_category=ClaimCategory.RECOMMENDATION,
                actual_value="fund ad_*",
                expected_value="0 allocations",
                result="REJECTED",
                severity="error",
                explanation="Prose recommends funding an ad when deterministic allocations are empty.",
            )
        )
        return ValidationOutcome(
            status=AcceptanceStatus.REJECTED_CONTRADICTION,
            accepted=False,
            diagnostics=diagnostics,
        )
    if has_incomplete_evidence and "all metrics settled" in synth_l:
        diagnostics.append(
            ValidationDiagnostic(
                case_id=case_id,
                report_field="rationale_synthesis",
                claim_category=ClaimCategory.HYPOTHESIS,
                actual_value="all metrics settled",
                expected_value="uncertainty acknowledged",
                result="REJECTED",
                severity="error",
                explanation="Prose claims all metrics settled despite pending/unavailable evidence.",
            )
        )
        return ValidationOutcome(
            status=AcceptanceStatus.REJECTED_CONTRADICTION,
            accepted=False,
            diagnostics=diagnostics,
        )

    if getattr(report, "confidence_level", "medium") == "low":
        return ValidationOutcome(
            status=AcceptanceStatus.ACCEPTED_WITH_LOW_CONFIDENCE,
            accepted=True,
            diagnostics=diagnostics,
        )
    if any(d.severity == "warning" for d in diagnostics):
        return ValidationOutcome(
            status=AcceptanceStatus.ACCEPTED_WITH_WARNINGS,
            accepted=True,
            diagnostics=diagnostics,
        )
    return ValidationOutcome(
        status=AcceptanceStatus.ACCEPTED,
        accepted=True,
        diagnostics=diagnostics,
    )
