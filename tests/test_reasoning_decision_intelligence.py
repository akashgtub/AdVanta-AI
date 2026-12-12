"""Independent tests for semantic, provenance-aware, and numerical reasoning validation."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = REPO_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from openai_client import GroundedReasoningReport
from reasoning_validator import AcceptanceStatus, validate_reasoning_report


def test_allocation_id_and_derived_percentage_accepted() -> None:
    """Genuine allocation IDs and reproducible derived percentages are accepted without weakening checks."""
    rep = GroundedReasoningReport(
        verified_facts=["outcome-report_100 confirmed 10 outcomes on $50 spend."],
        historical_observations=["ad_76 allocated $130 out of $155 budget."],
        inferences=["Budget utilization is 83.87% with $25 unallocated."],
        missing_or_conflicting=[],
        confidence_level="high",
        rationale_synthesis="Fund ad_76 ($130, 83.87% utilization) based on $5.00 CPO.",
        cited_source_ids=["outcome-report_100", "ad_76"],
    )
    out = validate_reasoning_report(
        case_id="case_275",
        report=rep,
        allowed_context="case_275 outcome-report_100 $155 $130 $25 $50 10",
        evidence_ids={"case_275", "outcome-report_100"},
        allocation_ids={"ad_76"},
        metric_ids={"ad_76"},
        provenance_map={"ad_76": ["outcome-report_100"]},
        allocations=[{"ad_variant_id": "ad_76", "allocation_usd": 130}],
        has_incomplete_evidence=False,
        budget_usd=155.0,
        unallocated_usd=25.0,
        derived_metrics=[{"ad_variant_id": "ad_76", "spend_usd": 50.0, "outcomes": 10}],
    )
    assert out.accepted is True
    assert out.status == AcceptanceStatus.ACCEPTED


def test_invalid_identifier_and_broken_provenance_rejected() -> None:
    """Hallucinated IDs and broken provenance links are strictly rejected with diagnostics."""
    bad_id = GroundedReasoningReport(
        verified_facts=["Fake ad_999."],
        rationale_synthesis="Fund ad_999.",
        cited_source_ids=["ad_999"],
    )
    out_id = validate_reasoning_report(
        case_id="case_x",
        report=bad_id,
        allowed_context="case_x",
        evidence_ids={"case_x"},
        allocation_ids=set(),
        metric_ids=set(),
        provenance_map={},
        allocations=[],
        has_incomplete_evidence=False,
    )
    assert out_id.accepted is False
    assert out_id.status == AcceptanceStatus.REJECTED_INVALID_IDENTIFIER

    good_rep = GroundedReasoningReport(
        verified_facts=["outcome-report_1"],
        rationale_synthesis="Valid.",
        cited_source_ids=["outcome-report_1"],
    )
    out_prov = validate_reasoning_report(
        case_id="case_x",
        report=good_rep,
        allowed_context="case_x outcome-report_1",
        evidence_ids={"case_x", "outcome-report_1"},
        allocation_ids={"ad_1"},
        metric_ids={"ad_1"},
        provenance_map={"ad_1": ["outcome-report_missing"]},
        allocations=[{"ad_variant_id": "ad_1", "allocation_usd": 50}],
        has_incomplete_evidence=False,
    )
    assert out_prov.accepted is False
    assert out_prov.status == AcceptanceStatus.REJECTED_BROKEN_PROVENANCE


def test_hallucinated_number_and_low_confidence_handling() -> None:
    """Arbitrary ungrounded numbers are rejected; low confidence is explicitly classified."""
    bad_num = GroundedReasoningReport(
        verified_facts=["Observed 9999 conversions."],
        rationale_synthesis="Observed 9999 conversions.",
        cited_source_ids=["case_x"],
    )
    out_num = validate_reasoning_report(
        case_id="case_x",
        report=bad_num,
        allowed_context="case_x $100",
        evidence_ids={"case_x"},
        allocation_ids=set(),
        metric_ids=set(),
        provenance_map={},
        allocations=[],
        has_incomplete_evidence=False,
        budget_usd=100.0,
        unallocated_usd=100.0,
    )
    assert out_num.accepted is False
    assert out_num.status == AcceptanceStatus.REJECTED_NUMERICAL_ERROR

    low_conf = GroundedReasoningReport(
        verified_facts=["Limited sample."],
        rationale_synthesis="Keep $100 unallocated.",
        confidence_level="low",
        cited_source_ids=["case_x"],
    )
    out_low = validate_reasoning_report(
        case_id="case_x",
        report=low_conf,
        allowed_context="case_x $100",
        evidence_ids={"case_x"},
        allocation_ids=set(),
        metric_ids=set(),
        provenance_map={},
        allocations=[],
        has_incomplete_evidence=True,
        budget_usd=100.0,
        unallocated_usd=100.0,
    )
    assert out_low.accepted is True
    assert out_low.status == AcceptanceStatus.ACCEPTED_WITH_LOW_CONFIDENCE
