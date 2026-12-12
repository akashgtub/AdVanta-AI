"""Independent tests for the Campaign Decision Intelligence Engine."""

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
from decision_intelligence import build_decision_intelligence_brief
from evidence_resolver import get_case_scopes
from langgraph_agent import build_marketing_graph, run_langgraph_case
from metric_calculator import compute_case_performances
from openai_client import OpenAIClient


def test_decision_intelligence_brief_captures_channels_risks_and_alternatives() -> None:
    """DecisionIntelligenceBrief accurately reflects real campaign channels, risks, and calibrated confidence."""
    ctx = DatasetContext(REPO_ROOT / "dataset")
    try:
        req = {r.case_id: r for r in ctx.load_requests("marketing_requests.csv")}["case_77"]
        cfg = replace(DEFAULT_MODEL_CONFIG, enable_llm=False)
        graph = build_marketing_graph(ctx, OpenAIClient(cfg, api_key=""))
        row, trace, errs = run_langgraph_case(graph, req)

        assert errs == []
        di = trace["decision_intelligence"]
        assert di is not None
        assert di["case_id"] == "case_77"
        assert di["allocated_usd"] + di["unallocated_usd"] == req.budget_usd
        assert di["calibrated_confidence"] == "high"
        assert len(di["channel_comparisons"]) >= 1
        assert any(r["risk_type"] == "measurement_risk" for r in di["risks"])
        assert any(a["selected"] is True for a in di["alternatives"])
    finally:
        ctx.close()


def test_decision_intelligence_insufficient_evidence_calibration() -> None:
    """Empty eligible deliveries calibrate confidence to insufficient_evidence with high evidence_risk."""
    ctx = DatasetContext(REPO_ROOT / "dataset")
    try:
        req = {r.case_id: r for r in ctx.load_requests("marketing_requests.csv")}["case_77"]
        brief = build_decision_intelligence_brief(
            req=req,
            perfs=[],
            allocations=[],
            unallocated_usd=req.budget_usd,
            comparisons=[],
        )
        assert brief.calibrated_confidence == "insufficient_evidence"
        assert any(r.risk_type == "evidence_risk" and r.severity == "high" for r in brief.risks)
        assert any(a.action == "COLLECT_MORE_EVIDENCE" and a.selected for a in brief.alternatives)
    finally:
        ctx.close()
