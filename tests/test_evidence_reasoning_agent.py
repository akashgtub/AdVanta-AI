"""Offline tests for the repaired evidence_reasoning LangGraph node and grounding checks."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from openai import LengthFinishReasonError

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = REPO_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import DEFAULT_MODEL_CONFIG, DEFAULT_MODEL_NAME
from context_loader import DatasetContext
from langgraph_agent import build_marketing_graph, run_langgraph_case
from openai_client import GroundedReasoningReport, OpenAIClient, RequestUnderstanding


def test_evidence_reasoning_node_executes_and_propagates_state() -> None:
    """evidence_reasoning node executes in LangGraph, propagates GroundedReasoningReport, and enriches rationale."""
    ctx = DatasetContext(REPO_ROOT / "dataset")
    try:
        req = {r.case_id: r for r in ctx.load_requests("marketing_requests.csv")}["case_77"]

        class MockCompletions:
            def parse(self, **kwargs):
                rf = kwargs.get("response_format")
                if rf is RequestUnderstanding:
                    parsed = RequestUnderstanding(
                        extracted_objective=req.objective,  # type: ignore[arg-type]
                        requested_actions=["allocate_budget", "analyze_or_propose_ab_test"],
                        constraints_summary="Keep failed_guide_delivery_rate <= 8%.",
                    )
                else:
                    parsed = GroundedReasoningReport(
                        verified_facts=["ad_158 in scope_167 passed failed_guide_delivery_rate at 7.14%."],
                        historical_observations=["ab-test_77 varied ad copy and CTA label."],
                        inferences=["Attribute lift to the full variant rather than one isolated element."],
                        missing_or_conflicting=[],
                        confidence_level="high",
                        rationale_synthesis="Evidence confirms ad_158 in scope_167 satisfies all constraints.",
                        cited_source_ids=["scope_167", "ab-test_77"],
                    )
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))],
                    usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50, total_tokens=150),
                )

        cfg = replace(DEFAULT_MODEL_CONFIG, enable_llm=True, model_name=DEFAULT_MODEL_NAME, max_retries=0)
        client = OpenAIClient(cfg, client=SimpleNamespace(chat=SimpleNamespace(completions=MockCompletions())))
        graph = build_marketing_graph(ctx, client)
        row, trace, errs = run_langgraph_case(graph, req)

        assert errs == []
        assert "evidence_reasoning" in trace["node_history"]
        assert trace["grounded_reasoning"] is not None
        assert trace["decision_mode"] == "openai_assisted"
        assert "Evidence confirms ad_158 in scope_167 satisfies all constraints." in row["rationale"]
    finally:
        ctx.close()


def test_length_finish_reason_classified_as_incomplete_fallback() -> None:
    """LengthFinishReasonError routes cleanly to fallback_incomplete without fabricating output."""
    ctx = DatasetContext(REPO_ROOT / "dataset")
    try:
        req = {r.case_id: r for r in ctx.load_requests("marketing_requests.csv")}["case_77"]

        def _raise_len(**_kwargs):
            raise LengthFinishReasonError.__new__(LengthFinishReasonError)

        cfg = replace(DEFAULT_MODEL_CONFIG, enable_llm=True, model_name=DEFAULT_MODEL_NAME, max_retries=0)
        client = OpenAIClient(cfg, client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=_raise_len))))
        report, status, _ = client.reason_with_evidence(
            req=req,
            evidence_packet="case=case_77",
            allowed_source_ids={"case_77"},
            allocations=[],
            has_incomplete_evidence=False,
        )
        assert report is None
        assert status == "fallback_incomplete"
        assert client.usage.fallback_reasons.get("incomplete_output_length") == 1
    finally:
        ctx.close()


def test_canonical_evidence_packet_completeness_on_10_genuine_cases() -> None:
    """All 10 genuine dataset cases preserve 100% of evidence_refs source_ids with zero silent truncation."""
    from decision_engine import solve_case
    from evidence_registry import build_canonical_evidence_registry
    from evidence_resolver import get_case_scopes
    from metric_calculator import compute_case_performances

    cids = ["case_275", "case_77", "case_52", "case_101", "case_48", "case_71", "case_36", "case_37", "case_162", "case_457"]
    ctx = DatasetContext(REPO_ROOT / "dataset")
    try:
        reqs = {r.case_id: r for r in ctx.load_requests("marketing_requests.csv")}
        for cid in cids:
            req = reqs[cid]
            scopes = get_case_scopes(ctx, cid)
            perfs = compute_case_performances(ctx, req, scopes)
            row, _ = solve_case(ctx, req)
            pkt = build_canonical_evidence_registry(
                req=req,
                perfs=perfs,
                allocations=row["allocations_json"],
                unallocated_usd=row["unallocated_budget_usd"],
                creative_recs=row["creative_recommendations_json"],
                comparisons=row["comparisons_json"],
                evidence_refs=row["evidence_refs_json"],
            )
            assert pkt.omitted_records == [], f"Unexpected omission on {cid}: {pkt.omitted_records}"
            assert len(pkt.compact_text) <= 5500
            expected_ids = {r["source_id"] for r in row["evidence_refs_json"]} | {cid}
            assert pkt.allowed_source_ids == expected_ids
            for sid in expected_ids:
                assert sid in pkt.compact_text
    finally:
        ctx.close()
