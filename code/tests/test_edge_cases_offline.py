"""Comprehensive offline reliability, edge-case, and regression tests (zero live API calls)."""

from __future__ import annotations

import csv
import json
import sqlite3
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
from openai import APITimeoutError, RateLimitError

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import DEFAULT_MODEL_CONFIG, DEFAULT_MODEL_NAME
from context_loader import DatasetContext
from creative_catalog import inspect_media_file
from decision_engine import solve_case
from evidence_resolver import (
    get_ab_tests_for_deliveries,
    get_deliveries_for_scopes,
    get_latest_ad_limits,
    get_latest_outcome_reports,
    get_latest_secondary_reports,
)
from metric_calculator import compute_case_performances
from models import MarketingRequest
from openai_client import OpenAIClient, RequestUnderstanding
from validator import REQUIRED_COLUMNS, validate_case_row, validate_csv_file


def _dummy_request(
    *,
    case_id: str = "case_edge_1",
    campaign_id: str = "campaign_01",
    as_of: str = "2026-10-15",
    budget_usd: float = 100.0,
    objective: str = "cost_per_outcome",
    question: str = "Allocate budget safely based on confirmed outcomes.",
) -> MarketingRequest:
    return MarketingRequest(
        case_id=case_id,
        campaign_id=campaign_id,
        question=question,
        as_of=as_of,
        decision_deadline="2026-10-30",
        budget_usd=budget_usd,
        objective=objective,
        success_event="paid_order",
        outcome_value_usd=50.0,
        incentive_cost_usd=None,
        secondary_metric="cancellation_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )


def _create_isolated_dataset(base_dir: Path) -> Path:
    """Create a tiny synthetic dataset folder matching all 8 SQLite schemas + briefs."""
    ds = base_dir / "dataset_synth"
    (ds / "briefs").mkdir(parents=True)
    (ds / "briefs" / "campaign_01.md").write_text(
        "# campaign_01 — Synthetic Test Campaign\nSuccess Event: paid_order\nAttribution Window: 7d\n",
        encoding="utf-8",
    )

    with open(ds / "marketing_requests.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case_id",
                "campaign_id",
                "question",
                "as_of",
                "decision_deadline",
                "budget_usd",
                "objective",
                "success_event",
                "outcome_value_usd",
                "incentive_cost_usd",
                "secondary_metric",
                "secondary_operator",
                "secondary_limit_pct",
            ]
        )
        w.writerow(
            [
                "case_s1",
                "campaign_01",
                "Allocate budget across eligible ads.",
                "2026-10-15",
                "2026-10-30",
                "100",
                "cost_per_outcome",
                "paid_order",
                "50",
                "",
                "cancellation_rate",
                "<=",
                "10",
            ]
        )

    # 1. ads.sqlite
    c_ads = sqlite3.connect(ds / "ads.sqlite")
    c_ads.execute(
        "CREATE TABLE ads (ad_id TEXT, campaign_id TEXT, ad_copy TEXT, cta TEXT, media_path TEXT, ad_source TEXT, brand TEXT)"
    )
    c_ads.executemany(
        "INSERT INTO ads VALUES (?,?,?,?,?,?,?)",
        [
            ("ad_a", "campaign_01", "Buy A", "Shop Now", "", "client", "TestClient"),
            ("ad_b", "campaign_01", "Buy B", "Order", "", "client", "TestClient"),
        ],
    )
    c_ads.commit()
    c_ads.close()

    # 2. ad_limits.sqlite
    c_lim = sqlite3.connect(ds / "ad_limits.sqlite")
    c_lim.execute(
        "CREATE TABLE ad_limits (limit_id TEXT, scope_id TEXT, ad_id TEXT, max_spend_usd REAL, remaining_capacity INTEGER, effective_on TEXT, reported_on TEXT, reason TEXT)"
    )
    c_lim.executemany(
        "INSERT INTO ad_limits VALUES (?,?,?,?,?,?,?,?)",
        [
            ("lim_old", "sc_1", "ad_a", 60.0, None, "2026-10-10", "2026-10-10", "Cap at 60"),
            ("lim_future", "sc_1", "ad_a", 999.0, None, "2026-10-20", "2026-10-20", "Future cap increase must be ignored"),
            ("lim_b", "sc_1", "ad_b", 80.0, None, "2026-10-10", "2026-10-10", "Cap at 80"),
        ],
    )
    c_lim.commit()
    c_lim.close()

    # 3. case_scopes.sqlite
    c_sc = sqlite3.connect(ds / "case_scopes.sqlite")
    c_sc.execute(
        "CREATE TABLE case_scopes (scope_id TEXT, case_id TEXT, country TEXT, region TEXT, audience TEXT, platform TEXT, channel TEXT, device TEXT, os TEXT, language TEXT, age_band TEXT, eligible INTEGER, max_spend_usd REAL)"
    )
    c_sc.executemany(
        "INSERT INTO case_scopes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            ("sc_1", "case_s1", "US", "West", "Adults", "Meta", "Feed", None, None, None, None, 1, 90.0),
            ("sc_inelig", "case_s1", "US", "East", "Teens", "Meta", "Feed", None, None, None, None, 0, 50.0),
        ],
    )
    c_sc.commit()
    c_sc.close()

    # 4. delivery_report.sqlite
    c_del = sqlite3.connect(ds / "delivery_report.sqlite")
    c_del.execute(
        "CREATE TABLE delivery_report (delivery_id TEXT, scope_id TEXT, delivery_date TEXT, impressions INTEGER, clicks INTEGER, interactions INTEGER, video_starts INTEGER, spend_usd REAL, ad_id TEXT)"
    )
    c_del.executemany(
        "INSERT INTO delivery_report VALUES (?,?,?,?,?,?,?,?,?)",
        [
            ("del_a", "sc_1", "2026-10-12", 1000, 100, 0, 0, 50.0, "ad_a"),
            ("del_b", "sc_1", "2026-10-12", 1000, 100, 0, 0, 50.0, "ad_b"),
            ("del_future", "sc_1", "2026-10-25", 500, 50, 0, 0, 10.0, "ad_b"),
        ],
    )
    c_del.commit()
    c_del.close()

    # 5. outcome_reports.sqlite
    c_out = sqlite3.connect(ds / "outcome_reports.sqlite")
    c_out.execute(
        "CREATE TABLE outcome_reports (report_id TEXT, delivery_id TEXT, event TEXT, stage TEXT, count INTEGER, reported_on TEXT, settles_on TEXT, measurement_definition TEXT)"
    )
    c_out.executemany(
        "INSERT INTO outcome_reports VALUES (?,?,?,?,?,?,?,?)",
        [
            ("out_a1", "del_a", "paid_order", "outcome", 5, "2026-10-13", "2026-10-13", "confirmed"),
            ("out_a2", "del_a", "paid_order", "outcome", 10, "2026-10-14", "2026-10-14", "confirmed"),
            ("out_a_fut", "del_a", "paid_order", "outcome", 99, "2026-10-20", "2026-10-20", "future"),
            ("out_b1", "del_b", "paid_order", "outcome", 5, "2026-10-14", "2026-10-14", "confirmed"),
        ],
    )
    c_out.commit()
    c_out.close()

    # 6. secondary_reports.sqlite
    c_sec = sqlite3.connect(ds / "secondary_reports.sqlite")
    c_sec.execute(
        "CREATE TABLE secondary_reports (report_id TEXT, delivery_id TEXT, metric TEXT, numerator INTEGER, denominator INTEGER, window_days INTEGER, reported_on TEXT, settles_on TEXT)"
    )
    c_sec.executemany(
        "INSERT INTO secondary_reports VALUES (?,?,?,?,?,?,?,?)",
        [
            ("sec_a1", "del_a", "cancellation_rate", 4, 100, 7, "2026-10-14", "2026-10-14"),
            ("sec_a_fut", "del_a", "cancellation_rate", 95, 100, 7, "2026-10-20", "2026-10-20"),
            ("sec_b1", "del_b", "cancellation_rate", 5, 100, 7, "2026-10-14", "2026-10-14"),
        ],
    )
    c_sec.commit()
    c_sec.close()

    # 7. ab_tests.sqlite
    c_ab = sqlite3.connect(ds / "ab_tests.sqlite")
    c_ab.execute(
        "CREATE TABLE ab_tests (comparison_id TEXT, arm_id TEXT, delivery_id TEXT, assignment_method TEXT, changed_element TEXT, held_fixed TEXT, reported_on TEXT)"
    )
    c_ab.commit()
    c_ab.close()

    # 8. video_segment_metrics.sqlite
    c_vid = sqlite3.connect(ds / "video_segment_metrics.sqlite")
    c_vid.execute(
        "CREATE TABLE video_segment_metrics (segment_report_id TEXT, delivery_id TEXT, segment_start_ms INTEGER, segment_end_ms INTEGER, playbacks_at_start INTEGER, playbacks_at_end INTEGER, cta_clicks INTEGER, reported_on TEXT)"
    )
    c_vid.commit()
    c_vid.close()

    return ds


def test_malformed_csv_and_duplicate_case_ids_rejected(tmp_path: Path) -> None:
    """Validator catches malformed CSV headers, corrupt JSON cells, and duplicate case IDs."""
    req = _dummy_request(case_id="case_dup")
    bad_header_csv = tmp_path / "bad_header.csv"
    bad_header_csv.write_text("case_id,wrong_col\ncase_dup,1\n", encoding="utf-8")
    errs_hdr = validate_csv_file(bad_header_csv, [req])
    assert any("Header mismatch" in e for e in errs_hdr)

    dup_csv = tmp_path / "dup.csv"
    with open(dup_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(REQUIRED_COLUMNS)
        for _ in range(2):
            w.writerow(["case_dup", "[]", "100", "[]", "[]", "[]", '[{"source_id":"case_dup","detail":"ok"}]', "r"])
    errs_dup = validate_csv_file(dup_csv, [req])
    assert any("Row count" in e or "mismatch" in e.lower() for e in errs_dup)

    bad_json_csv = tmp_path / "bad_json.csv"
    with open(bad_json_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(REQUIRED_COLUMNS)
        w.writerow(["case_dup", "{broken_json", "100", "[]", "[]", "[]", "[]", "ok"])
    errs_json = validate_csv_file(bad_json_csv, [req])
    assert any("invalid JSON" in e for e in errs_json)


def test_empty_history_and_missing_brief_safe_fallback(tmp_path: Path) -> None:
    """Missing campaign brief and empty delivery history leave budget unallocated safely."""
    ds = _create_isolated_dataset(tmp_path)
    ctx = DatasetContext(ds)
    try:
        req = _dummy_request(case_id="case_missing_brief", campaign_id="campaign_unknown", budget_usd=75.0)
        row, trace = solve_case(ctx, req)
        assert row["allocations_json"] == []
        assert row["unallocated_budget_usd"] == 75.0
        assert trace["brief_path"] is None
        assert validate_case_row(ctx, req, row) == []
    finally:
        ctx.close()


def test_strict_as_of_cutoff_and_conflicting_snapshot_resolution(tmp_path: Path) -> None:
    """Future > as_of evidence is dropped across all tables and latest pre-cutoff snapshot wins."""
    ds = _create_isolated_dataset(tmp_path)
    ctx = DatasetContext(ds)
    try:
        delivs = get_deliveries_for_scopes(ctx, ["sc_1"], "2026-10-15")
        assert [d.delivery_id for d in delivs] == ["del_a", "del_b"]

        outs = get_latest_outcome_reports(ctx, ["del_a"], "2026-10-15")
        assert outs[("del_a", "paid_order")].report_id == "out_a2"
        assert outs[("del_a", "paid_order")].count == 10

        secs = get_latest_secondary_reports(ctx, ["del_a"], "2026-10-15")
        assert secs[("del_a", "cancellation_rate")].report_id == "sec_a1"
        assert secs[("del_a", "cancellation_rate")].numerator == 4

        lims = get_latest_ad_limits(ctx, ["sc_1"], "2026-10-15")
        assert lims[("sc_1", "ad_a")].limit_id == "lim_old"
        assert lims[("sc_1", "ad_a")].max_spend_usd == 60.0
    finally:
        ctx.close()


def test_scope_and_ad_cap_conflicts_reconcile_budget(tmp_path: Path) -> None:
    """Scope cap ($90), ad_a cap ($60), ad_b cap ($80) on $100 budget -> $60 + $30 = $90, $10 unallocated."""
    ds = _create_isolated_dataset(tmp_path)
    ctx = DatasetContext(ds)
    try:
        req = ctx.load_requests("marketing_requests.csv")[0]
        row, _ = solve_case(ctx, req)
        allocs = {a["ad_variant_id"]: a["allocation_usd"] for a in row["allocations_json"]}
        assert allocs == {"ad_a": 60, "ad_b": 30}
        assert row["unallocated_budget_usd"] == 10
        assert validate_case_row(ctx, req, row) == []
    finally:
        ctx.close()


def test_zero_and_tiny_budget_behavior() -> None:
    """Zero budget produces 0 allocations, $0 unallocated, and proposed test flagged fits_budget=False."""
    ctx = DatasetContext(REPO_ROOT / "dataset")
    try:
        base_req = ctx.load_requests("marketing_requests.csv")[0]
        zero_req = replace(base_req, budget_usd=0.0, question="Should we launch a new follow-up A/B test or reserve now?")
        row, _ = solve_case(ctx, zero_req)
        assert row["allocations_json"] == []
        assert row["unallocated_budget_usd"] == 0
        assert validate_case_row(ctx, zero_req, row) == []
        for comp in row["comparisons_json"]:
            if comp.get("status") == "proposed" and "fits_budget" in comp:
                assert comp["fits_budget"] is False
    finally:
        ctx.close()


def test_pending_unavailable_and_zero_outcome_metrics_not_coerced(tmp_path: Path) -> None:
    """Pending/0-outcome/0-denominator records yield JSON null rather than coerced zero."""
    ds = _create_isolated_dataset(tmp_path)
    c_out = sqlite3.connect(ds / "outcome_reports.sqlite")
    c_out.execute("DELETE FROM outcome_reports")
    c_out.executemany(
        "INSERT INTO outcome_reports VALUES (?,?,?,?,?,?,?,?)",
        [
            ("out_pend", "del_a", "paid_order", "outcome", None, "2026-10-14", "2026-10-20", "pending"),
            ("out_zero", "del_b", "paid_order", "outcome", 0, "2026-10-14", "2026-10-14", "confirmed zero"),
        ],
    )
    c_out.commit()
    c_out.close()

    c_sec = sqlite3.connect(ds / "secondary_reports.sqlite")
    c_sec.execute("DELETE FROM secondary_reports")
    c_sec.execute(
        "INSERT INTO secondary_reports VALUES (?,?,?,?,?,?,?,?)",
        ("sec_zero_den", "del_b", "cancellation_rate", 0, 0, 7, "2026-10-14", "2026-10-14"),
    )
    c_sec.commit()
    c_sec.close()

    ctx = DatasetContext(ds)
    try:
        req = ctx.load_requests("marketing_requests.csv")[0]
        row, _ = solve_case(ctx, req)
        assert row["allocations_json"] == []
        assert row["unallocated_budget_usd"] == 100.0
        dm_by_ad = {d["ad_variant_id"]: d for d in row["decision_metrics_json"]}
        assert dm_by_ad["ad_a"]["primary"]["status"] in {"pending", "unavailable"}
        assert dm_by_ad["ad_a"]["primary"]["value"] is None
        assert dm_by_ad["ad_b"]["qualifying_outcomes"] == 0
        assert dm_by_ad["ad_b"]["primary"]["value"] is None
        assert dm_by_ad["ad_b"]["secondary"]["value"] is None
        assert dm_by_ad["ad_b"]["secondary"]["status"] != "pass"
        assert "pending" in row["rationale"].lower() or "unallocated" in row["rationale"].lower()
    finally:
        ctx.close()


def test_invalid_creative_media_path_handled_safely() -> None:
    """Missing creative file reports exists=False cleanly without raising."""
    meta = inspect_media_file(str(REPO_ROOT / "dataset"), "media/nonexistent/missing_image.jpg")
    assert meta["exists"] is False


def test_openai_timeout_ratelimit_generic_and_budget_exhaustion_fallbacks() -> None:
    """APITimeoutError, RateLimitError, unexpected SDK exceptions, and $2 cap exhaustion fall back cleanly."""
    req = _dummy_request(question="Propose an A/B test on the video creative and opening caption.")
    req_http = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    resp_429 = httpx.Response(429, request=req_http)

    for err in [
        APITimeoutError(request=req_http),
        RateLimitError("rate limited", response=resp_429, body=None),
        openai.BadRequestError("malformed schema", response=httpx.Response(400, request=req_http), body=None),
        RuntimeError("Simulated length/refusal interrupt"),
    ]:
        mock_sdk = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(parse=lambda **_: (_ for _ in ()).throw(err))
            )
        )
        cfg = replace(
            DEFAULT_MODEL_CONFIG,
            enable_llm=True,
            enable_cache=False,
            max_retries=0,
            model_name=DEFAULT_MODEL_NAME,
        )
        client = OpenAIClient(cfg, client=mock_sdk)
        parsed, status, _ = client.understand_request(req)
        assert parsed is None
        assert status == "fallback_unavailable"
        assert client.usage.calls_fallback == 1

    # Budget exhaustion stops live calls before exceeding $2.00 cap
    called = {"count": 0}

    def _mock_parse(**kwargs):
        called["count"] += 1
        return SimpleNamespace(usage=None, choices=[SimpleNamespace(message=SimpleNamespace(parsed=None))])

    mock_sdk2 = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=_mock_parse)))
    cfg2 = replace(DEFAULT_MODEL_CONFIG, enable_llm=True, hard_budget_usd=2.0, max_retries=0)
    client2 = OpenAIClient(cfg2, client=mock_sdk2)
    client2.usage.estimated_cost_usd = 2.0
    parsed2, status2, _ = client2.understand_request(req)
    assert parsed2 is None
    assert status2 == "fallback_budget_limit"
    assert called["count"] == 0
    assert client2.usage.remaining_hard_budget_usd == 0.0


def test_openai_exact_cache_consistency_offline() -> None:
    """Identical requests reuse OpenAI structured output cache without duplicate SDK calls."""
    req = _dummy_request(question="Analyze the creative asset and compare A/B test arms.")
    call_counter = {"n": 0}

    def _mock_parse(**kwargs):
        call_counter["n"] += 1
        parsed = RequestUnderstanding(
            extracted_objective="cost_per_outcome",
            requested_actions=["compare arms"],
            constraints_summary="Keep cancellation_rate <= 10%.",
        )
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))],
        )

    mock_sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=_mock_parse)))
    cfg = replace(
        DEFAULT_MODEL_CONFIG,
        enable_llm=True,
        enable_cache=True,
        model_name=DEFAULT_MODEL_NAME,
        max_retries=0,
    )
    client = OpenAIClient(cfg, client=mock_sdk)
    p1, s1, _ = client.understand_request(req)
    p2, s2, _ = client.understand_request(req)
    assert p1 is not None and p2 is not None
    assert s1 == "openai_ok" and s2 == "openai_cached"
    assert call_counter["n"] == 1
    assert client.usage.cache_hits == 1


def test_phase2_creative_and_ab_reasoning_regressions() -> None:
    """New creative brief uses null ad_variant_id; A/B varied vs held_fixed never contradicts; retention prompts populate."""
    ctx = DatasetContext(REPO_ROOT / "dataset")
    try:
        reqs = {r.case_id: r for r in ctx.load_requests("marketing_requests.csv")}
        # 1. New creative brief -> null ad_variant_id
        row_275, _ = solve_case(ctx, reqs["case_275"])
        crecs_275 = row_275["creative_recommendations_json"]
        assert len(crecs_275) == 1
        assert crecs_275[0]["ad_variant_id"] is None
        assert crecs_275[0]["source_id"] == "ad_77"
        assert validate_case_row(ctx, reqs["case_275"], row_275) == []

        # 2. A/B copy/CTA varied excludes contradictory copy/CTA from held_fixed and warns on multi-var
        for cid in ["case_52", "case_77", "case_457"]:
            row, _ = solve_case(ctx, reqs[cid])
            for comp in row["comparisons_json"]:
                if comp.get("status") == "analyzed":
                    varied_l = {x.lower() for x in comp["varied"]}
                    hf_l = {x.lower() for x in comp["held_fixed"]}
                    if "ad copy" in varied_l:
                        assert "copy" not in hf_l
                    if "cta label" in varied_l:
                        assert "cta" not in hf_l
                    if len(comp["varied"]) > 1:
                        assert "Multiple elements varied" in comp["finding"]

        # 3. Artwork retention cases populate grounded creative recommendations citing ad-limit/ad
        for cid in ["case_52", "case_101", "case_103", "case_162", "case_457"]:
            row, _ = solve_case(ctx, reqs[cid])
            assert len(row["creative_recommendations_json"]) >= 1
            assert validate_case_row(ctx, reqs[cid], row) == []
    finally:
        ctx.close()
