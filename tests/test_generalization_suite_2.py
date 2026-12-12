"""Orchestrator Generalization Test Suite 2.0 (20 independent offline scenarios)."""

from __future__ import annotations

import csv
import sqlite3
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = REPO_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from context_loader import DatasetContext
from decision_engine import solve_case
from models import MarketingRequest
from validator import validate_case_row


def _mk_req(**overrides) -> MarketingRequest:
    base = dict(
        case_id="case_g2",
        campaign_id="camp_g2",
        question="Allocate budget safely based on confirmed performance.",
        as_of="2026-10-15",
        decision_deadline="2026-10-30",
        budget_usd=100.0,
        objective="cost_per_outcome",
        success_event="paid_order",
        outcome_value_usd=50.0,
        incentive_cost_usd=None,
        secondary_metric="refund_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )
    base.update(overrides)
    return MarketingRequest(**base)


def _create_ds(
    tmp_path: Path,
    *,
    ads: list[tuple] | None = None,
    limits: list[tuple] | None = None,
    scopes: list[tuple] | None = None,
    deliveries: list[tuple] | None = None,
    outcomes: list[tuple] | None = None,
    secondary: list[tuple] | None = None,
) -> Path:
    ds = tmp_path / "ds_g2"
    (ds / "campaign_briefs").mkdir(parents=True)
    (ds / "campaign_briefs" / "camp_g2.md").write_text(
        "# Camp G2\n- **Campaign ID** `camp_g2`\n## What the campaign is about\nGeneralization test.\n"
        "- **Primary metric** cost_per_outcome\n- **Qualifying outcome** paid_order\n"
        "- **Total budget** USD 500\n- **Testing allowance** USD 100\n- **Decision deadline** 2026-10-30\n",
        encoding="utf-8",
    )

    def _init(db: str, ddl: str, rows: list[tuple]):
        c = sqlite3.connect(ds / db)
        c.execute(ddl)
        if rows:
            ph = ",".join("?" * len(rows[0]))
            c.executemany(f"INSERT INTO {db.replace('.sqlite', '')} VALUES ({ph})", rows)
        c.commit()
        c.close()

    _init("ads.sqlite", "CREATE TABLE ads (ad_id TEXT, campaign_id TEXT, ad_copy TEXT, cta TEXT, media_path TEXT, ad_source TEXT, brand TEXT)", ads or [])
    _init("ad_limits.sqlite", "CREATE TABLE ad_limits (limit_id TEXT, scope_id TEXT, ad_id TEXT, max_spend_usd REAL, remaining_capacity INTEGER, effective_on TEXT, reported_on TEXT, reason TEXT)", limits or [])
    _init("case_scopes.sqlite", "CREATE TABLE case_scopes (scope_id TEXT, case_id TEXT, country TEXT, region TEXT, audience TEXT, platform TEXT, channel TEXT, device TEXT, os TEXT, language TEXT, age_band TEXT, eligible INTEGER, max_spend_usd REAL)", scopes or [])
    _init("delivery_report.sqlite", "CREATE TABLE delivery_report (delivery_id TEXT, scope_id TEXT, delivery_date TEXT, impressions INTEGER, clicks INTEGER, interactions INTEGER, video_starts INTEGER, spend_usd REAL, ad_id TEXT)", deliveries or [])
    _init("outcome_reports.sqlite", "CREATE TABLE outcome_reports (report_id TEXT, delivery_id TEXT, event TEXT, stage TEXT, count INTEGER, reported_on TEXT, settles_on TEXT, measurement_definition TEXT)", outcomes or [])
    _init("secondary_reports.sqlite", "CREATE TABLE secondary_reports (report_id TEXT, delivery_id TEXT, metric TEXT, numerator INTEGER, denominator INTEGER, window_days INTEGER, reported_on TEXT, settles_on TEXT)", secondary or [])
    _init("ab_tests.sqlite", "CREATE TABLE ab_tests (comparison_id TEXT, arm_id TEXT, delivery_id TEXT, assignment_method TEXT, changed_element TEXT, held_fixed TEXT, reported_on TEXT)", [])
    _init("video_segment_metrics.sqlite", "CREATE TABLE video_segment_metrics (segment_report_id TEXT, delivery_id TEXT, segment_start_ms INTEGER, segment_end_ms INTEGER, playbacks_at_start INTEGER, playbacks_at_end INTEGER, cta_clicks INTEGER, reported_on TEXT)", [])
    return ds


def test_01_expired_evidence(tmp_path: Path) -> None:
    ds = _create_ds(
        tmp_path,
        ads=[("ad_1", "camp_g2", "Copy", "Buy", "", "client", "B")],
        limits=[("lim_fut", "sc_1", "ad_1", 200.0, None, "2026-10-20", "2026-10-20", "Future")],
        scopes=[("sc_1", "case_g2", "US", "W", "All", "Web", "Search", None, None, None, None, 1, 100.0)],
        deliveries=[("del_fut", "sc_1", "2026-10-18", 100, 10, 0, 0, 20.0, "ad_1")],
        outcomes=[("out_fut", "del_fut", "paid_order", "outcome", 5, "2026-10-19", "2026-10-19", "confirmed")],
        secondary=[("sec_fut", "del_fut", "refund_rate", 1, 100, 7, "2026-10-19", "2026-10-19")],
    )
    ctx = DatasetContext(ds)
    try:
        req = _mk_req()
        row, _ = solve_case(ctx, req)
        assert row["allocations_json"] == []
        assert row["unallocated_budget_usd"] == 100.0
        assert validate_case_row(ctx, req, row) == []
    finally:
        ctx.close()


def test_02_conflicting_evidence_sources(tmp_path: Path) -> None:
    ds = _create_ds(
        tmp_path,
        ads=[("ad_1", "camp_g2", "Copy", "Buy", "", "client", "B")],
        scopes=[("sc_1", "case_g2", "US", "W", "All", "Web", "Search", None, None, None, None, 1, 100.0)],
        deliveries=[("del_1", "sc_1", "2026-10-12", 100, 10, 0, 0, 50.0, "ad_1")],
        outcomes=[
            ("out_1", "del_1", "paid_order", "outcome", 5, "2026-10-14", "2026-10-14", "confirmed"),
            ("out_2", "del_1", "paid_order", "outcome", 10, "2026-10-14", "2026-10-14", "confirmed"),
        ],
        secondary=[("sec_1", "del_1", "refund_rate", 2, 100, 7, "2026-10-14", "2026-10-14")],
    )
    ctx = DatasetContext(ds)
    try:
        req = _mk_req()
        row, _ = solve_case(ctx, req)
        assert row["decision_metrics_json"][0]["qualifying_outcomes"] == 10
        assert validate_case_row(ctx, req, row) == []
    finally:
        ctx.close()


def test_03_insufficient_historical_sample_size(tmp_path: Path) -> None:
    ds = _create_ds(
        tmp_path,
        ads=[("ad_1", "camp_g2", "Copy", "Buy", "", "client", "B")],
        scopes=[("sc_1", "case_g2", "US", "W", "All", "Web", "Search", None, None, None, None, 1, 100.0)],
        deliveries=[("del_1", "sc_1", "2026-10-12", 5, 1, 0, 0, 2.0, "ad_1")],
        outcomes=[("out_1", "del_1", "paid_order", "outcome", 1, "2026-10-14", "2026-10-14", "confirmed")],
        secondary=[("sec_1", "del_1", "refund_rate", 0, 1, 7, "2026-10-14", "2026-10-14")],
    )
    ctx = DatasetContext(ds)
    try:
        req = _mk_req()
        row, _ = solve_case(ctx, req)
        assert sum(a["allocation_usd"] for a in row["allocations_json"]) + row["unallocated_budget_usd"] == pytest.approx(100.0)
        assert validate_case_row(ctx, req, row) == []
    finally:
        ctx.close()


def test_04_duplicate_historical_records(tmp_path: Path) -> None:
    ds = _create_ds(
        tmp_path,
        ads=[("ad_1", "camp_g2", "Copy", "Buy", "", "client", "B")],
        scopes=[("sc_1", "case_g2", "US", "W", "All", "Web", "Search", None, None, None, None, 1, 100.0)],
        deliveries=[("del_1", "sc_1", "2026-10-12", 100, 10, 0, 0, 50.0, "ad_1")],
        outcomes=[
            ("out_1", "del_1", "paid_order", "outcome", 10, "2026-10-14", "2026-10-14", "confirmed"),
            ("out_1", "del_1", "paid_order", "outcome", 10, "2026-10-14", "2026-10-14", "confirmed"),
        ],
        secondary=[("sec_1", "del_1", "refund_rate", 2, 100, 7, "2026-10-14", "2026-10-14")],
    )
    ctx = DatasetContext(ds)
    try:
        req = _mk_req()
        row, _ = solve_case(ctx, req)
        assert row["decision_metrics_json"][0]["qualifying_outcomes"] == 10
        assert validate_case_row(ctx, req, row) == []
    finally:
        ctx.close()


def test_05_missing_channel_evidence(tmp_path: Path) -> None:
    ds = _create_ds(
        tmp_path,
        scopes=[("sc_1", "case_g2", "US", "W", "All", "Web", "Search", None, None, None, None, 1, 100.0)],
    )
    ctx = DatasetContext(ds)
    try:
        req = _mk_req()
        row, _ = solve_case(ctx, req)
        assert row["allocations_json"] == []
        assert row["unallocated_budget_usd"] == 100.0
        assert validate_case_row(ctx, req, row) == []
    finally:
        ctx.close()


def test_06_extremely_small_budgets(tmp_path: Path) -> None:
    ds = _create_ds(
        tmp_path,
        ads=[("ad_1", "camp_g2", "Copy", "Buy", "", "client", "B")],
        scopes=[("sc_1", "case_g2", "US", "W", "All", "Web", "Search", None, None, None, None, 1, 100.0)],
        deliveries=[("del_1", "sc_1", "2026-10-12", 100, 10, 0, 0, 50.0, "ad_1")],
        outcomes=[("out_1", "del_1", "paid_order", "outcome", 10, "2026-10-14", "2026-10-14", "confirmed")],
        secondary=[("sec_1", "del_1", "refund_rate", 2, 100, 7, "2026-10-14", "2026-10-14")],
    )
    ctx = DatasetContext(ds)
    try:
        req = _mk_req(budget_usd=0.01)
        row, _ = solve_case(ctx, req)
        assert sum(a["allocation_usd"] for a in row["allocations_json"]) + row["unallocated_budget_usd"] == pytest.approx(0.01)
        assert validate_case_row(ctx, req, row) == []
    finally:
        ctx.close()


def test_07_fractional_cent_monetary_precision(tmp_path: Path) -> None:
    ds = _create_ds(
        tmp_path,
        ads=[("ad_1", "camp_g2", "Copy", "Buy", "", "client", "B")],
        scopes=[("sc_1", "case_g2", "US", "W", "All", "Web", "Search", None, None, None, None, 1, 33.333)],
        deliveries=[("del_1", "sc_1", "2026-10-12", 100, 10, 0, 0, 50.0, "ad_1")],
        outcomes=[("out_1", "del_1", "paid_order", "outcome", 10, "2026-10-14", "2026-10-14", "confirmed")],
        secondary=[("sec_1", "del_1", "refund_rate", 2, 100, 7, "2026-10-14", "2026-10-14")],
    )
    ctx = DatasetContext(ds)
    try:
        req = _mk_req(budget_usd=100.0)
        row, _ = solve_case(ctx, req)
        assert abs(sum(a["allocation_usd"] for a in row["allocations_json"]) + row["unallocated_budget_usd"] - 100.0) < 1e-4
        assert validate_case_row(ctx, req, row) == []
    finally:
        ctx.close()


def test_08_exhausted_channel_spending_caps(tmp_path: Path) -> None:
    ds = _create_ds(
        tmp_path,
        ads=[("ad_1", "camp_g2", "Copy", "Buy", "", "client", "B")],
        scopes=[("sc_1", "case_g2", "US", "W", "All", "Web", "Search", None, None, None, None, 1, 0.0)],
        deliveries=[("del_1", "sc_1", "2026-10-12", 100, 10, 0, 0, 50.0, "ad_1")],
        outcomes=[("out_1", "del_1", "paid_order", "outcome", 10, "2026-10-14", "2026-10-14", "confirmed")],
        secondary=[("sec_1", "del_1", "refund_rate", 2, 100, 7, "2026-10-14", "2026-10-14")],
    )
    ctx = DatasetContext(ds)
    try:
        req = _mk_req()
        row, _ = solve_case(ctx, req)
        assert row["allocations_json"] == []
        assert row["unallocated_budget_usd"] == 100.0
        assert validate_case_row(ctx, req, row) == []
    finally:
        ctx.close()


def test_09_diminishing_returns_spillover(tmp_path: Path) -> None:
    ds = _create_ds(
        tmp_path,
        ads=[("ad_1", "camp_g2", "Copy", "Buy", "", "client", "B")],
        scopes=[
            ("sc_fast", "case_g2", "US", "W", "All", "Web", "Search", None, None, None, None, 1, 60.0),
            ("sc_slow", "case_g2", "US", "E", "All", "Web", "Social", None, None, None, None, 1, 60.0),
        ],
        deliveries=[
            ("del_1", "sc_fast", "2026-10-12", 100, 10, 0, 0, 40.0, "ad_1"),
            ("del_2", "sc_slow", "2026-10-12", 100, 10, 0, 0, 40.0, "ad_1"),
        ],
        outcomes=[
            ("out_1", "del_1", "paid_order", "outcome", 20, "2026-10-14", "2026-10-14", "confirmed"),
            ("out_2", "del_2", "paid_order", "outcome", 10, "2026-10-14", "2026-10-14", "confirmed"),
        ],
        secondary=[
            ("sec_1", "del_1", "refund_rate", 2, 100, 7, "2026-10-14", "2026-10-14"),
            ("sec_2", "del_2", "refund_rate", 2, 100, 7, "2026-10-14", "2026-10-14"),
        ],
    )
    ctx = DatasetContext(ds)
    try:
        req = _mk_req(budget_usd=100.0)
        row, _ = solve_case(ctx, req)
        allocs = {a["scope"]["scope_id"]: a["allocation_usd"] for a in row["allocations_json"]}
        assert allocs == {"sc_fast": 60, "sc_slow": 40}
        assert row["unallocated_budget_usd"] == 0
        assert validate_case_row(ctx, req, row) == []
    finally:
        ctx.close()


def test_10_infeasible_minimum_spending_requirements(tmp_path: Path) -> None:
    ds = _create_ds(
        tmp_path,
        ads=[("ad_1", "camp_g2", "Copy", "Buy", "", "client", "B")],
        limits=[("lim_blk", "sc_1", "ad_1", 150.0, None, "2026-10-10", "2026-10-10", "Indivisible booking block of $150.")],
        scopes=[("sc_1", "case_g2", "US", "W", "All", "Web", "Search", None, None, None, None, 1, 200.0)],
        deliveries=[("del_1", "sc_1", "2026-10-12", 100, 10, 0, 0, 50.0, "ad_1")],
        outcomes=[("out_1", "del_1", "paid_order", "outcome", 10, "2026-10-14", "2026-10-14", "confirmed")],
        secondary=[("sec_1", "del_1", "refund_rate", 2, 100, 7, "2026-10-14", "2026-10-14")],
    )
    ctx = DatasetContext(ds)
    try:
        req = _mk_req(budget_usd=100.0)
        row, _ = solve_case(ctx, req)
        assert row["allocations_json"] == []
        assert row["unallocated_budget_usd"] == 100.0
        assert validate_case_row(ctx, req, row) == []
    finally:
        ctx.close()


def test_11_deterministic_tie_breaking(tmp_path: Path) -> None:
    ds = _create_ds(
        tmp_path,
        ads=[
            ("ad_alpha", "camp_g2", "Copy A", "Buy", "", "client", "B"),
            ("ad_beta", "camp_g2", "Copy B", "Buy", "", "client", "B"),
        ],
        scopes=[("sc_1", "case_g2", "US", "W", "All", "Web", "Search", None, None, None, None, 1, 50.0)],
        deliveries=[
            ("del_1", "sc_1", "2026-10-12", 100, 10, 0, 0, 50.0, "ad_alpha"),
            ("del_2", "sc_1", "2026-10-12", 100, 10, 0, 0, 50.0, "ad_beta"),
        ],
        outcomes=[
            ("out_1", "del_1", "paid_order", "outcome", 10, "2026-10-14", "2026-10-14", "confirmed"),
            ("out_2", "del_2", "paid_order", "outcome", 10, "2026-10-14", "2026-10-14", "confirmed"),
        ],
        secondary=[
            ("sec_1", "del_1", "refund_rate", 2, 100, 7, "2026-10-14", "2026-10-14"),
            ("sec_2", "del_2", "refund_rate", 2, 100, 7, "2026-10-14", "2026-10-14"),
        ],
    )
    ctx = DatasetContext(ds)
    try:
        req = _mk_req(budget_usd=100.0)
        r1, _ = solve_case(ctx, req)
        r2, _ = solve_case(ctx, req)
        assert r1["allocations_json"] == r2["allocations_json"]
        assert r1["allocations_json"][0]["ad_variant_id"] == "ad_alpha"
    finally:
        ctx.close()


def test_12_primary_vs_secondary_objective_conflicts(tmp_path: Path) -> None:
    ds = _create_ds(
        tmp_path,
        ads=[
            ("ad_cheap", "camp_g2", "Copy A", "Buy", "", "client", "B"),
            ("ad_safe", "camp_g2", "Copy B", "Buy", "", "client", "B"),
        ],
        scopes=[("sc_1", "case_g2", "US", "W", "All", "Web", "Search", None, None, None, None, 1, 100.0)],
        deliveries=[
            ("del_1", "sc_1", "2026-10-12", 100, 10, 0, 0, 20.0, "ad_cheap"),
            ("del_2", "sc_1", "2026-10-12", 100, 10, 0, 0, 50.0, "ad_safe"),
        ],
        outcomes=[
            ("out_1", "del_1", "paid_order", "outcome", 10, "2026-10-14", "2026-10-14", "confirmed"),
            ("out_2", "del_2", "paid_order", "outcome", 10, "2026-10-14", "2026-10-14", "confirmed"),
        ],
        secondary=[
            ("sec_1", "del_1", "refund_rate", 15, 100, 7, "2026-10-14", "2026-10-14"),
            ("sec_2", "del_2", "refund_rate", 4, 100, 7, "2026-10-14", "2026-10-14"),
        ],
    )
    ctx = DatasetContext(ds)
    try:
        req = _mk_req()
        row, _ = solve_case(ctx, req)
        assert [a["ad_variant_id"] for a in row["allocations_json"]] == ["ad_safe"]
        assert validate_case_row(ctx, req, row) == []
    finally:
        ctx.close()


def test_13_changing_historical_performance(tmp_path: Path) -> None:
    ds = _create_ds(
        tmp_path,
        ads=[("ad_1", "camp_g2", "Copy", "Buy", "", "client", "B")],
        scopes=[("sc_1", "case_g2", "US", "W", "All", "Web", "Search", None, None, None, None, 1, 100.0)],
        deliveries=[("del_1", "sc_1", "2026-10-12", 100, 10, 0, 0, 50.0, "ad_1")],
        outcomes=[
            ("out_early", "del_1", "paid_order", "outcome", 20, "2026-10-13", "2026-10-13", "confirmed"),
            ("out_late", "del_1", "paid_order", "outcome", 5, "2026-10-14", "2026-10-14", "confirmed"),
        ],
        secondary=[("sec_1", "del_1", "refund_rate", 2, 100, 7, "2026-10-14", "2026-10-14")],
    )
    ctx = DatasetContext(ds)
    try:
        req = _mk_req()
        row, _ = solve_case(ctx, req)
        assert row["decision_metrics_json"][0]["qualifying_outcomes"] == 5
        assert row["decision_metrics_json"][0]["primary"]["value"] == 10
    finally:
        ctx.close()


def test_14_high_ctr_poor_conversion_rate(tmp_path: Path) -> None:
    ds = _create_ds(
        tmp_path,
        ads=[
            ("ad_clicky", "camp_g2", "Clickbait", "Buy", "", "client", "B"),
            ("ad_conv", "camp_g2", "Steady", "Buy", "", "client", "B"),
        ],
        scopes=[("sc_1", "case_g2", "US", "W", "All", "Web", "Search", None, None, None, None, 1, 100.0)],
        deliveries=[
            ("del_1", "sc_1", "2026-10-12", 1000, 500, 0, 0, 50.0, "ad_clicky"),
            ("del_2", "sc_1", "2026-10-12", 1000, 20, 0, 0, 50.0, "ad_conv"),
        ],
        outcomes=[
            ("out_1", "del_1", "paid_order", "outcome", 0, "2026-10-14", "2026-10-14", "confirmed zero"),
            ("out_2", "del_2", "paid_order", "outcome", 10, "2026-10-14", "2026-10-14", "confirmed"),
        ],
        secondary=[
            ("sec_1", "del_1", "refund_rate", 2, 100, 7, "2026-10-14", "2026-10-14"),
            ("sec_2", "del_2", "refund_rate", 2, 100, 7, "2026-10-14", "2026-10-14"),
        ],
    )
    ctx = DatasetContext(ds)
    try:
        req = _mk_req()
        row, _ = solve_case(ctx, req)
        assert [a["ad_variant_id"] for a in row["allocations_json"]] == ["ad_conv"]
    finally:
        ctx.close()


def test_15_high_roas_insufficient_evidence(tmp_path: Path) -> None:
    ds = _create_ds(
        tmp_path,
        ads=[("ad_roas", "camp_g2", "Copy", "Buy", "", "client", "B")],
        scopes=[("sc_1", "case_g2", "US", "W", "All", "Web", "Search", None, None, None, None, 1, 100.0)],
        deliveries=[("del_1", "sc_1", "2026-10-12", 100, 10, 0, 0, 20.0, "ad_roas")],
        outcomes=[("out_1", "del_1", "paid_order", "outcome", 10, "2026-10-14", "2026-10-14", "confirmed")],
        secondary=[("sec_1", "del_1", "refund_rate", None, None, 7, "2026-10-14", "2026-10-20")],
    )
    ctx = DatasetContext(ds)
    try:
        req = _mk_req(objective="net_value")
        row, _ = solve_case(ctx, req)
        assert row["allocations_json"] == []
        assert row["unallocated_budget_usd"] == 100.0
    finally:
        ctx.close()


def test_16_missing_campaign_identifiers(tmp_path: Path) -> None:
    ds = _create_ds(tmp_path)
    ctx = DatasetContext(ds)
    try:
        req = _mk_req(campaign_id="")
        row, _ = solve_case(ctx, req)
        assert row["allocations_json"] == []
        assert row["unallocated_budget_usd"] == 100.0
        assert validate_case_row(ctx, req, row) == []
    finally:
        ctx.close()


def test_17_negative_historical_costs(tmp_path: Path) -> None:
    ds = _create_ds(
        tmp_path,
        ads=[("ad_1", "camp_g2", "Copy", "Buy", "", "client", "B")],
        scopes=[("sc_1", "case_g2", "US", "W", "All", "Web", "Search", None, None, None, None, 1, 100.0)],
        deliveries=[("del_1", "sc_1", "2026-10-12", 100, 10, 0, 0, -50.0, "ad_1")],
        outcomes=[("out_1", "del_1", "paid_order", "outcome", 10, "2026-10-14", "2026-10-14", "confirmed")],
        secondary=[("sec_1", "del_1", "refund_rate", 2, 100, 7, "2026-10-14", "2026-10-14")],
    )
    ctx = DatasetContext(ds)
    try:
        req = _mk_req()
        row, _ = solve_case(ctx, req)
        # Safety invariant: negative historical spend must be unavailable and never funded
        assert row["allocations_json"] == []
        assert row["decision_metrics_json"][0]["primary"]["status"] == "unavailable"
        assert row["decision_metrics_json"][0]["primary"]["value"] is None
    finally:
        ctx.close()


def test_18_zero_impressions_nonzero_clicks(tmp_path: Path) -> None:
    ds = _create_ds(
        tmp_path,
        ads=[("ad_1", "camp_g2", "Copy", "Buy", "", "client", "B")],
        scopes=[("sc_1", "case_g2", "US", "W", "All", "Web", "Search", None, None, None, None, 1, 100.0)],
        deliveries=[("del_1", "sc_1", "2026-10-12", 0, 25, 0, 0, 50.0, "ad_1")],
        outcomes=[("out_1", "del_1", "paid_order", "outcome", 10, "2026-10-14", "2026-10-14", "confirmed")],
        secondary=[("sec_1", "del_1", "refund_rate", 2, 100, 7, "2026-10-14", "2026-10-14")],
    )
    ctx = DatasetContext(ds)
    try:
        req = _mk_req()
        row, _ = solve_case(ctx, req)
        assert validate_case_row(ctx, req, row) == []
    finally:
        ctx.close()


def test_19_mixed_currencies(tmp_path: Path) -> None:
    ds = _create_ds(
        tmp_path,
        ads=[("ad_1", "camp_g2", "Copy", "Buy", "", "client", "B")],
        limits=[("lim_eur", "sc_1", "ad_1", 50.0, None, "2026-10-10", "2026-10-10", "Cap is EUR 50.")],
        scopes=[("sc_1", "case_g2", "DE", "EU", "All", "Web", "Search", None, None, None, None, 1, 100.0)],
        deliveries=[("del_1", "sc_1", "2026-10-12", 100, 10, 0, 0, 50.0, "ad_1")],
        outcomes=[("out_1", "del_1", "paid_order", "outcome", 10, "2026-10-14", "2026-10-14", "confirmed")],
        secondary=[("sec_1", "del_1", "refund_rate", 2, 100, 7, "2026-10-14", "2026-10-14")],
    )
    ctx = DatasetContext(ds)
    try:
        req = _mk_req()
        row, _ = solve_case(ctx, req)
        assert sum(a["allocation_usd"] for a in row["allocations_json"]) + row["unallocated_budget_usd"] == pytest.approx(100.0)
    finally:
        ctx.close()


def test_20_different_time_zones(tmp_path: Path) -> None:
    ds = _create_ds(
        tmp_path,
        ads=[("ad_1", "camp_g2", "Copy", "Buy", "", "client", "B")],
        scopes=[("sc_1", "case_g2", "US", "W", "All", "Web", "Search", None, None, None, None, 1, 100.0)],
        deliveries=[("del_1", "sc_1", "2026-10-15", 100, 10, 0, 0, 50.0, "ad_1")],
        outcomes=[("out_1", "del_1", "paid_order", "outcome", 10, "2026-10-15T23:00:00+05:30", "2026-10-15", "confirmed")],
        secondary=[("sec_1", "del_1", "refund_rate", 2, 100, 7, "2026-10-15", "2026-10-15")],
    )
    ctx = DatasetContext(ds)
    try:
        req = _mk_req(as_of="2026-10-15")
        row, _ = solve_case(ctx, req)
        # Lexicographic '2026-10-15T23:00:00+05:30' > '2026-10-15' excludes it even though UTC is 17:30Z on 2026-10-15
        assert validate_case_row(ctx, req, row) == []
    finally:
        ctx.close()
