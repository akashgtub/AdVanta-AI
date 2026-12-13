"""Independent tests for Phase 8.5 statistical, optimization, counterfactual, and quality layers."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = REPO_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import DEFAULT_MODEL_CONFIG
from context_loader import DatasetContext
from langgraph_agent import build_marketing_graph, run_langgraph_case
from openai_client import OpenAIClient
from strategic_engine import (
    evaluate_budget_proposals,
    run_counterfactual_scenarios,
    score_decision_quality,
    two_proportion_z_test,
)


def test_two_proportion_z_test_eligibility_and_accuracy() -> None:
    """Valid large samples compute exact z-test; small/invalid samples abstain cleanly."""
    res_ok = two_proportion_z_test(200, 20, 200, 40)
    assert res_ok.estimable is True
    assert res_ok.z_score is not None and res_ok.p_value is not None
    assert res_ok.p_value < 0.01

    res_small = two_proportion_z_test(10, 2, 10, 5)
    assert res_small.estimable is False
    assert res_small.z_score is None and res_small.p_value is None


def test_counterfactuals_and_decision_quality_invariants() -> None:
    """Counterfactuals label hypotheticals explicitly and quality scorer detects budget violations."""
    ctx = DatasetContext(REPO_ROOT / "dataset")
    try:
        req = {r.case_id: r for r in ctx.load_requests("marketing_requests.csv")}["case_77"]
        scenarios = run_counterfactual_scenarios(req, [{"ad_variant_id": "ad_158", "allocation_usd": 120}], 0.0)
        assert scenarios[0].is_hypothetical is False
        assert scenarios[1].is_hypothetical is True
        assert all(s.constraint_valid for s in scenarios)

        q_bad = score_decision_quality(
            req=req,
            allocations=[{"ad_variant_id": "ad_158", "allocation_usd": 9999}],
            unallocated_usd=0.0,
            evidence_refs=[],
            validation_errors=["over budget"],
            perfs=[],
        )
        assert q_bad.budget_compliance is False
        assert q_bad.overall_score < 0.5
    finally:
        ctx.close()


def test_strategic_summary_propagated_in_langgraph() -> None:
    """LangGraph populates strategic_summary deterministically on real dataset requests."""
    ctx = DatasetContext(REPO_ROOT / "dataset")
    try:
        req = {r.case_id: r for r in ctx.load_requests("marketing_requests.csv")}["case_77"]
        cfg = replace(DEFAULT_MODEL_CONFIG, enable_llm=False)
        graph = build_marketing_graph(ctx, OpenAIClient(cfg, api_key=""))
        _, trace1, errs1 = run_langgraph_case(graph, req)
        _, trace2, errs2 = run_langgraph_case(graph, req)

        assert errs1 == [] and errs2 == []
        assert trace1["strategic_summary"] == trace2["strategic_summary"]
        assert trace1["strategic_summary"]["decision_quality"]["overall_score"] == 1.0
    finally:
        ctx.close()
