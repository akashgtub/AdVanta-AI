"""Integration, fallback, LangGraph, and regression tests for OpenAI + LangGraph agent."""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import httpx
from openai import APIConnectionError, AuthenticationError

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import DEFAULT_MODEL_CONFIG, get_openai_api_key
from context_loader import DatasetContext
from langgraph_agent import build_marketing_graph, run_langgraph_case
from main import run_pipeline
from openai_client import CreativeExplanation, OpenAIClient, RequestUnderstanding
from validator import validate_case_row


@pytest.fixture(scope="module")
def ctx():
    c = DatasetContext(REPO_ROOT / "dataset")
    yield c
    c.close()


def test_env_configuration_loaded_without_exposing_key() -> None:
    """Verify .env variables load via python-dotenv and OPENAI_MODEL is set."""
    key = get_openai_api_key()
    assert isinstance(key, str)
    assert len(key) > 0
    assert bool(DEFAULT_MODEL_CONFIG.model_name)


def test_sample_37_deterministic_regression(tmp_path: Path) -> None:
    """All 37 sample requests match worked plans exactly via deterministic LangGraph path."""
    pred_csv = tmp_path / "sample_pred.csv"
    traces = tmp_path / "sample_traces.jsonl"
    rc = run_pipeline(
        dataset_dir=REPO_ROOT / "dataset",
        requests_file="sample_marketing_requests.csv",
        output_csv=pred_csv,
        traces_jsonl=traces,
        usage_report_md=None,
        enable_llm=False,
    )
    assert rc == 0

    with open(REPO_ROOT / "dataset" / "sample_output.csv", newline="", encoding="utf-8") as f:
        gold = {r["case_id"]: r for r in csv.DictReader(f)}
    with open(pred_csv, newline="", encoding="utf-8") as f:
        pred = {r["case_id"]: r for r in csv.DictReader(f)}

    assert set(gold.keys()) == set(pred.keys()) == {f"case_{i:02d}" for i in range(1, 36)} | {"case_636", "case_637"}
    for cid, g in gold.items():
        p = pred[cid]
        ga = sorted((x["ad_variant_id"], x["scope"]["scope_id"], float(x["allocation_usd"])) for x in json.loads(g["allocations_json"]))
        pa = sorted((x["ad_variant_id"], x["scope"]["scope_id"], float(x["allocation_usd"])) for x in json.loads(p["allocations_json"]))
        assert ga == pa, f"Allocation mismatch on {cid}"
        assert abs(float(g["unallocated_budget_usd"]) - float(p["unallocated_budget_usd"])) < 1e-6


def test_langgraph_execution_and_nodes(ctx: DatasetContext) -> None:
    """LangGraph executes full node sequence cleanly and logs valid trace."""
    req = ctx.load_requests("sample_marketing_requests.csv")[0]
    cfg = replace(DEFAULT_MODEL_CONFIG, enable_llm=False)
    client = OpenAIClient(cfg, api_key="")
    graph = build_marketing_graph(ctx, client)
    row, trace, errs = run_langgraph_case(graph, req)

    assert errs == []
    assert trace["decision_mode"] == "deterministic_only"
    assert trace["fallback_applied"] is True
    assert trace["node_history"] == [
        "request_understanding",
        "fallback",
        "evidence_retrieval",
        "performance_analysis",
        "decision",
        "creative_analysis",
        "experiment_analysis",
        "validation",
    ]
    assert validate_case_row(ctx, req, row) == []


def test_openai_missing_key_and_api_failure_fallback(ctx: DatasetContext) -> None:
    """Missing key or OpenAI API/auth errors route cleanly to fallback_node without exposing secrets."""
    req = ctx.load_requests("sample_marketing_requests.csv")[0]

    # Case A: Missing API key
    cfg = replace(DEFAULT_MODEL_CONFIG, enable_llm=True)
    client_no_key = OpenAIClient(cfg, api_key="")
    assert client_no_key.is_available() is False
    graph = build_marketing_graph(ctx, client_no_key)
    row, trace, errs = run_langgraph_case(graph, req)
    assert errs == []
    assert trace["llm_status"] == "fallback_unavailable"
    assert trace["decision_mode"] == "deterministic_fallback"
    assert trace["fallback_applied"] is True

    # Case B: Simulated APIConnectionError / AuthenticationError
    dummy_req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")

    class FailingCompletions:
        def parse(self, **_kwargs):
            raise APIConnectionError(request=dummy_req)

    fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=FailingCompletions()))
    client_err = OpenAIClient(cfg, client=fake_sdk)
    graph_err = build_marketing_graph(ctx, client_err)
    row_e, trace_e, errs_e = run_langgraph_case(graph_err, req)
    assert errs_e == []
    assert trace_e["llm_status"] == "fallback_unavailable"
    assert client_err.usage.fallback_reasons.get("api_error") == 2
    assert validate_case_row(ctx, req, row_e) == []

    class AuthErrCompletions:
        def parse(self, **_kwargs):
            resp = httpx.Response(401, request=dummy_req)
            raise AuthenticationError("invalid key", response=resp, body=None)

    fake_auth = SimpleNamespace(chat=SimpleNamespace(completions=AuthErrCompletions()))
    client_auth = OpenAIClient(cfg, client=fake_auth)
    graph_auth = build_marketing_graph(ctx, client_auth)
    row_a, trace_a, errs_a = run_langgraph_case(graph_auth, req)
    assert errs_a == []
    assert trace_a["llm_status"] == "fallback_unavailable"
    assert client_auth._disabled_for_auth is True


def test_invalid_and_ungrounded_llm_response_fallback(ctx: DatasetContext) -> None:
    """Malformed, objective-mismatched, or ungrounded OpenAI outputs trigger deterministic fallback."""
    req = ctx.load_requests("sample_marketing_requests.csv")[0]
    cfg = replace(DEFAULT_MODEL_CONFIG, enable_llm=True)

    # Case A: Objective mismatch -> rejected -> fallback
    class BadObjCompletions:
        def parse(self, **_kwargs):
            msg = SimpleNamespace(
                parsed=RequestUnderstanding(
                    extracted_objective="net_value",
                    requested_actions=["allocate_budget"],
                    constraints_summary="test summary",
                )
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=msg)],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10, total_tokens=20),
            )

    client_bad = OpenAIClient(cfg, client=SimpleNamespace(chat=SimpleNamespace(completions=BadObjCompletions())))
    graph_bad = build_marketing_graph(ctx, client_bad)
    row, trace, errs = run_langgraph_case(graph_bad, req)
    assert errs == []
    assert trace["llm_status"] == "fallback_invalid"
    assert trace["decision_mode"] == "deterministic_fallback"

    # Case B: Valid understanding + ungrounded creative explanation (hallucinated ad_999) -> rejected
    class MixedCompletions:
        def parse(self, **kwargs):
            rf = kwargs.get("response_format")
            if rf is RequestUnderstanding:
                parsed = RequestUnderstanding(
                    extracted_objective=req.objective,  # type: ignore[arg-type]
                    requested_actions=["allocate_budget", "propose_ab_test"],
                    constraints_summary="10% uninstall cap, $180 budget",
                )
            else:
                parsed = CreativeExplanation(
                    creative_interpretation="Switch to ad_999 for $9999 savings.",
                    grounded_rationale_addition="Use ad_999 immediately.",
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))],
                usage=SimpleNamespace(prompt_tokens=15, completion_tokens=20, total_tokens=35),
            )

    client_ungr = OpenAIClient(cfg, client=SimpleNamespace(chat=SimpleNamespace(completions=MixedCompletions())))
    graph_ungr = build_marketing_graph(ctx, client_ungr)
    row2, _trace2, errs2 = run_langgraph_case(graph_ungr, req)
    assert errs2 == []
    assert "ad_999" not in row2["rationale"]
    assert "9999" not in row2["rationale"]
    assert client_ungr.usage.fallback_reasons.get("ungrounded_creative_output") == 1


def test_live_openai_connectivity_and_structured_output(ctx: DatasetContext) -> None:
    """Live integration test against OpenAI API using .env credentials."""
    client = OpenAIClient(DEFAULT_MODEL_CONFIG)
    if not client.is_available():
        pytest.skip("OpenAI API key or model not configured")

    req = ctx.load_requests("sample_marketing_requests.csv")[0]
    graph = build_marketing_graph(ctx, client)
    row, trace, errs = run_langgraph_case(graph, req)

    if trace["llm_status"] == "fallback_unavailable":
        pytest.skip("OpenAI API unreachable in this sandboxed network context")

    assert errs == []
    assert trace["decision_mode"] == "openai_assisted"
    assert trace["llm_status"] == "openai_ok"
    assert client.usage.calls_succeeded >= 1
    assert client.usage.total_tokens > 0
    assert validate_case_row(ctx, req, row) == []
