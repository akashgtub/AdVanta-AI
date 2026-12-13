"""Independent Phase 8.6 tests for LLM integration, statistics, optimization, and scenarios."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = REPO_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import DEFAULT_MODEL_CONFIG, DEFAULT_MODEL_NAME
from context_loader import DatasetContext
from langgraph_agent import build_marketing_graph, run_langgraph_case
from openai_client import GroundedReasoningReport, OpenAIClient, RequestUnderstanding
from strategic_engine import (
    optimize_constrained_budget,
    run_counterfactual_scenarios,
    two_proportion_z_test,
)


def test_statistical_wilson_ci_effect_size_and_abstention() -> None:
    """Wilson CI, risk difference, relative risk, and missing-denominator abstention work accurately."""
    res = two_proportion_z_test(200, 20, 200, 40)
    assert res.status == "ESTIMABLE"
    assert res.risk_difference == -0.1
    assert res.relative_risk == 0.5
    assert res.wilson_ci_arm1 is not None and res.wilson_ci_arm2 is not None
    assert res.wilson_ci_arm1[0] < 0.10 < res.wilson_ci_arm1[1]

    assert two_proportion_z_test(0, 0, 100, 10).status == "MISSING_DENOMINATOR"
    assert two_proportion_z_test(100, 120, 100, 10).status == "INVALID_EXPERIMENT_DESIGN"
    assert two_proportion_z_test(20, 2, 20, 5).status == "INSUFFICIENT_SAMPLE"


def test_constrained_optimizer_and_evidence_collection_scenario() -> None:
    """Optimizer returns OPTIMIZATION_NOT_JUSTIFIED on empty inventory; scenario tracks unallocated hold."""
    ctx = DatasetContext(REPO_ROOT / "dataset")
    try:
        req = {r.case_id: r for r in ctx.load_requests("marketing_requests.csv")}["case_77"]
        opt = optimize_constrained_budget(req, [], [])
        assert opt.status == "OPTIMIZATION_NOT_JUSTIFIED"
        assert opt.feasible is True

        scenarios = run_counterfactual_scenarios(req, [], req.budget_usd)
        assert any(s.scenario_id == "SCENARIO_EVIDENCE_COLLECTION" and s.is_hypothetical for s in scenarios)
    finally:
        ctx.close()


def test_intelligence_context_reaches_production_llm_prompt() -> None:
    """LangGraph passes intelligence_context (confidence, diagnosis, statistical/optimization status) into LLM prompt."""
    ctx = DatasetContext(REPO_ROOT / "dataset")
    try:
        req = {r.case_id: r for r in ctx.load_requests("marketing_requests.csv")}["case_77"]
        captured_prompts: list[str] = []

        class MockCompletions:
            def parse(self, **kwargs):
                rf = kwargs.get("response_format")
                if rf is RequestUnderstanding:
                    parsed = RequestUnderstanding(
                        extracted_objective=req.objective,  # type: ignore[arg-type]
                        requested_actions=["allocate_budget"],
                        constraints_summary="Keep failed_guide_delivery_rate <= 8%.",
                    )
                else:
                    captured_prompts.append(kwargs["messages"][1]["content"])
                    parsed = GroundedReasoningReport(
                        verified_facts=["ab-test_77 varied ad copy and CTA label."],
                        rationale_synthesis="Evidence confirms ad_158 in scope_167 satisfies constraints.",
                        cited_source_ids=["scope_167", "ab-test_77"],
                    )
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))],
                    usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50, total_tokens=150),
                )

        cfg = replace(DEFAULT_MODEL_CONFIG, enable_llm=True, model_name=DEFAULT_MODEL_NAME, max_retries=0)
        client = OpenAIClient(cfg, client=SimpleNamespace(chat=SimpleNamespace(completions=MockCompletions())))
        graph = build_marketing_graph(ctx, client)
        _, trace, errs = run_langgraph_case(graph, req)

        assert errs == []
        assert len(captured_prompts) == 1
        assert "intelligence_context" in captured_prompts[0]
        assert "calibrated_confidence" in captured_prompts[0]
        assert "optimization_status" in captured_prompts[0]
        assert trace["strategic_summary"]["constrained_optimization"]["status"] == "OPTIMIZED_ADVISORY"
    finally:
        ctx.close()
