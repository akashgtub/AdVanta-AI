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

from dotenv import load_dotenv
from config import DEFAULT_MODEL_CONFIG, DEFAULT_MODEL_NAME, get_openai_api_key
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


def test_env_configuration_loaded_without_exposing_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify safe documented defaults and python-dotenv loading without requiring real .env credentials."""
    # Safe non-secret model default works even without .env
    assert isinstance(DEFAULT_MODEL_CONFIG.model_name, str)
    assert len(DEFAULT_MODEL_CONFIG.model_name) > 0
    assert DEFAULT_MODEL_NAME == "gpt-4o-mini"

    # Missing key returns empty string cleanly without error
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert get_openai_api_key() == ""

    # Temporary .env loads isolated placeholder values via python-dotenv
    fake_env = tmp_path / ".env"
    fake_env.write_text("OPENAI_API_KEY=sk-test-placeholder-only\nOPENAI_MODEL=gpt-4o-mini\n", encoding="utf-8")
    load_dotenv(fake_env, override=True)
    try:
        assert get_openai_api_key() == "sk-test-placeholder-only"
    finally:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)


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


def test_openai_missing_key_and_api_failure_fallback(
    ctx: DatasetContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing key or OpenAI API/auth errors route cleanly to fallback_node without exposing secrets."""
    req = ctx.load_requests("sample_marketing_requests.csv")[0]
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    # Case A: Missing API key
    cfg = replace(DEFAULT_MODEL_CONFIG, enable_llm=True, model_name=DEFAULT_MODEL_NAME, max_retries=0)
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
    cfg = replace(DEFAULT_MODEL_CONFIG, enable_llm=True, model_name=DEFAULT_MODEL_NAME, max_retries=0)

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


@pytest.mark.live
def test_live_openai_connectivity_and_structured_output(ctx: DatasetContext) -> None:
    """Live integration test against OpenAI API using .env credentials (excluded from offline suite)."""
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


def test_hard_budget_limit_preserves_40_reserve(ctx: DatasetContext) -> None:
    """Hard $2.00 cumulative cap blocks further API calls once reached, preserving the $40 reserve."""
    req = ctx.load_requests("sample_marketing_requests.csv")[0]
    cfg = replace(DEFAULT_MODEL_CONFIG, enable_llm=True, hard_budget_usd=2.0)
    client = OpenAIClient(cfg, api_key="test-placeholder")
    assert cfg.total_api_budget_usd == 100.0
    assert cfg.protected_reserve_usd == 40.0
    assert DEFAULT_MODEL_CONFIG.hard_budget_usd <= 2.0
    assert cfg.hard_budget_usd == 2.0

    # Simulate spend already at the $2.00 ceiling
    client.usage.estimated_cost_usd = 2.0
    assert client.budget_exhausted() is True
    assert client.is_available() is False

    graph = build_marketing_graph(ctx, client)
    row, trace, errs = run_langgraph_case(graph, req)
    assert errs == []
    assert trace["llm_status"] == "fallback_budget_limit"
    assert trace["decision_mode"] == "deterministic_fallback"
    assert client.usage.calls_attempted == 0
    assert client.usage.remaining_hard_budget_usd == 0.0
    assert validate_case_row(ctx, req, row) == []


def test_exact_caching_and_selective_routing(ctx: DatasetContext) -> None:
    """Identical requests reuse cached OpenAI responses; simple requests use deterministic fast path."""
    reqs = ctx.load_requests("sample_marketing_requests.csv")
    complex_req = reqs[0]  # case_01 has test + timestamp -> triggers OpenAI understanding
    simple_req = reqs[1]   # case_02 has no creative/test/benchmark triggers -> selective fast path

    calls = {"n": 0}

    class CountingCompletions:
        def parse(self, **kwargs):
            calls["n"] += 1
            rf = kwargs.get("response_format")
            if rf is RequestUnderstanding:
                parsed = RequestUnderstanding(
                    extracted_objective=complex_req.objective,  # type: ignore[arg-type]
                    requested_actions=["allocate_budget", "propose_ab_test"],
                    constraints_summary="10% uninstall cap, $180 budget",
                )
            else:
                parsed = CreativeExplanation(
                    creative_interpretation="Segment 00:03–00:04 achieved 5.22 CTA clicks per 100 playbacks.",
                    grounded_rationale_addition="Focus test on 00:03–00:04.",
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))],
                usage=SimpleNamespace(prompt_tokens=20, completion_tokens=15, total_tokens=35),
            )

    cfg = replace(
        DEFAULT_MODEL_CONFIG,
        enable_llm=True,
        selective_llm=True,
        enable_cache=True,
        model_name=DEFAULT_MODEL_NAME,
        max_retries=0,
    )
    client = OpenAIClient(cfg, client=SimpleNamespace(chat=SimpleNamespace(completions=CountingCompletions())))
    graph = build_marketing_graph(ctx, client)

    # First call on complex_req invokes OpenAI (understanding + creative)
    _r1, tr1, e1 = run_langgraph_case(graph, complex_req)
    assert e1 == []
    assert tr1["llm_status"] == "openai_ok"
    first_calls = calls["n"]
    assert first_calls == 2

    # Second call on identical complex_req hits exact cache (0 new API calls)
    _r2, tr2, e2 = run_langgraph_case(graph, complex_req)
    assert e2 == []
    assert tr2["llm_status"] == "openai_cached"
    assert calls["n"] == first_calls
    assert client.usage.cache_hits >= 2

    # Simple request skips LLM via selective routing (0 new API calls)
    _r3, tr3, e3 = run_langgraph_case(graph, simple_req)
    assert e3 == []
    assert tr3["llm_status"] == "deterministic_fast_path"
    assert tr3["decision_mode"] == "deterministic_only"
    assert calls["n"] == first_calls
    assert client.usage.calls_skipped_selective == 1
