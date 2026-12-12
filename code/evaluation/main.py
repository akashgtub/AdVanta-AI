"""Independent end-to-end evaluator for all 500 scored requests."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
CODE_DIR = EVAL_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from context_loader import DatasetContext
from evidence_resolver import get_case_scopes
from metric_calculator import compute_case_performances
from models import MarketingRequest
from validator import REQUIRED_COLUMNS, validate_case_row


def evaluate_run(
    dataset_dir: Path,
    requests_file: str,
    output_csv: Path,
    traces_jsonl: Path,
    report_md: Path,
) -> int:
    ctx = DatasetContext(dataset_dir)
    try:
        requests = ctx.load_requests(requests_file)

        with open(output_csv, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header != REQUIRED_COLUMNS:
                raise ValueError(f"Unexpected CSV header: {header}")
            out_rows = {row[0]: dict(zip(REQUIRED_COLUMNS, row)) for row in reader}

        traces: dict[str, dict[str, Any]] = {}
        if traces_jsonl.exists():
            with open(traces_jsonl, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        obj = json.loads(line)
                        traces[obj["case_id"]] = obj

        verdicts: list[dict[str, Any]] = []
        mode_counts: Counter[str] = Counter()
        pass_cnt = 0
        fail_cnt = 0

        for req in requests:
            cid = req.case_id
            raw = out_rows.get(cid)
            trace = traces.get(cid)
            v = _evaluate_single_case(ctx, req, raw, trace)
            verdicts.append(v)
            mode_counts[v["decision_mode"]] += 1
            if v["verdict"] == "PASS":
                pass_cnt += 1
            else:
                fail_cnt += 1

        _write_evaluation_md(
            report_md, verdicts, pass_cnt, fail_cnt, mode_counts, output_csv, traces_jsonl
        )
        print(
            f"Evaluated {len(verdicts)} scored cases -> {report_md} "
            f"(PASS={pass_cnt}, FAIL={fail_cnt}, modes={dict(mode_counts)})"
        )
        return 0 if fail_cnt == 0 else 1
    finally:
        ctx.close()


def _evaluate_single_case(
    ctx: DatasetContext,
    req: MarketingRequest,
    raw: dict[str, str] | None,
    trace: dict[str, Any] | None,
) -> dict[str, Any]:
    cid = req.case_id
    mode = (trace.get("decision_mode") if trace else None) or "unknown"
    if raw is None:
        return {
            "case_id": cid,
            "campaign_id": req.campaign_id,
            "decision_mode": mode,
            "evidence": "FAIL",
            "reasoning": "FAIL",
            "decision": "FAIL",
            "verdict": "FAIL",
            "reason": "Missing row in output.csv",
            "steps": "N/A",
        }

    parsed_row = {
        "case_id": raw["case_id"],
        "allocations_json": json.loads(raw["allocations_json"]),
        "unallocated_budget_usd": float(raw["unallocated_budget_usd"]),
        "decision_metrics_json": json.loads(raw["decision_metrics_json"]),
        "creative_recommendations_json": json.loads(raw["creative_recommendations_json"]),
        "comparisons_json": json.loads(raw["comparisons_json"]),
        "evidence_refs_json": json.loads(raw["evidence_refs_json"]),
        "rationale": raw["rationale"],
    }

    ev_issues: list[str] = []
    rs_issues: list[str] = []
    dc_issues: list[str] = []

    # 1. Evidence check: brief retrieved, scopes valid, zero post-as_of citations (incl. video segments)
    if req.campaign_id not in ctx.briefs:
        ev_issues.append("Campaign brief missing")
    if trace is not None and not trace.get("brief_path"):
        ev_issues.append("Trace did not record brief retrieval")

    scopes = get_case_scopes(ctx, cid)
    for ref in parsed_row["evidence_refs_json"]:
        sid = ref.get("source_id", "")
        if sid.startswith("outcome-report_"):
            r = ctx.conn("outcome_reports").execute(
                "SELECT reported_on FROM outcome_reports WHERE report_id = ?", (sid,)
            ).fetchone()
            if not r or r["reported_on"] > req.as_of:
                ev_issues.append(f"Cited outcome report {sid} invalid or post-cutoff")
        elif sid.startswith("secondary-report_"):
            r = ctx.conn("secondary_reports").execute(
                "SELECT reported_on FROM secondary_reports WHERE report_id = ?", (sid,)
            ).fetchone()
            if not r or r["reported_on"] > req.as_of:
                ev_issues.append(f"Cited secondary report {sid} invalid or post-cutoff")
        elif sid.startswith("ad-limit_"):
            r = ctx.conn("ad_limits").execute(
                "SELECT reported_on FROM ad_limits WHERE limit_id = ?", (sid,)
            ).fetchone()
            if not r or r["reported_on"] > req.as_of:
                ev_issues.append(f"Cited ad_limit {sid} invalid or post-cutoff")
        elif sid.startswith("delivery_"):
            r = ctx.conn("delivery_report").execute(
                "SELECT delivery_date FROM delivery_report WHERE delivery_id = ?", (sid,)
            ).fetchone()
            if not r or r["delivery_date"] > req.as_of:
                ev_issues.append(f"Cited delivery {sid} invalid or post-cutoff")
        elif sid.startswith("ab-test_"):
            r = ctx.conn("ab_tests").execute(
                "SELECT MAX(reported_on) AS mx FROM ab_tests WHERE comparison_id = ?", (sid,)
            ).fetchone()
            if not r or not r["mx"] or r["mx"] > req.as_of:
                ev_issues.append(f"Cited ab_test {sid} invalid or post-cutoff")
        elif sid.startswith("video-segment_"):
            r = ctx.conn("video_segment_metrics").execute(
                "SELECT reported_on FROM video_segment_metrics WHERE segment_report_id = ?", (sid,)
            ).fetchone()
            if not r or r["reported_on"] > req.as_of:
                ev_issues.append(f"Cited video_segment {sid} invalid or post-cutoff")

    # 2. Reasoning check: recompute metrics & verify creative media & proposed test feasibility
    expected_perfs = compute_case_performances(ctx, req, scopes)
    exp_map = {
        (p.ad_id, p.scope.scope_id): p.to_decision_metric_dict()
        for p in expected_perfs
        if p.scope.eligible == 1
    }
    got_map = {
        (dm["ad_variant_id"], dm["scope"]["scope_id"]): dm
        for dm in parsed_row["decision_metrics_json"]
    }

    if set(exp_map.keys()) != set(got_map.keys()):
        rs_issues.append("decision_metrics_json key set differs from expected eligible deliveries")
    else:
        for k, exp in exp_map.items():
            got = got_map[k]
            if got["primary"] != exp["primary"] or got["secondary"] != exp["secondary"]:
                rs_issues.append(f"Metric mismatch on {k}")

    for crec in parsed_row["creative_recommendations_json"]:
        aid = crec.get("ad_variant_id")
        if aid and aid in ctx.ads:
            for mp in ctx.ads[aid].media_paths:
                if not (ctx.dataset_dir / mp).exists():
                    rs_issues.append(f"Missing media asset {mp} for {aid}")

    for comp in parsed_row["comparisons_json"]:
        if comp.get("status") == "proposed" and "estimated_cost_usd" in comp:
            if comp.get("available_for_test_usd") != parsed_row["unallocated_budget_usd"]:
                rs_issues.append("Proposed test available_for_test_usd != unallocated_budget_usd")
            expected_fit = (
                float(comp["available_for_test_usd"]) + 1e-9 >= float(comp["estimated_cost_usd"])
            )
            if comp.get("fits_budget") != expected_fit:
                rs_issues.append("Proposed test fits_budget boolean inconsistent")

    # 3. Decision check: full validator + creative eligibility
    dc_issues.extend(validate_case_row(ctx, req, parsed_row))
    perf_by_key = {(p.ad_id, p.scope.scope_id): p for p in expected_perfs}
    for alloc in parsed_row["allocations_json"]:
        k = (alloc["ad_variant_id"], alloc["scope"]["scope_id"])
        p = perf_by_key.get(k)
        if not p or not p.creative_eligible:
            dc_issues.append(f"Allocated to creative-ineligible variant {k}")

    ev_status = "PASS" if not ev_issues else "FAIL"
    rs_status = "PASS" if not rs_issues else "FAIL"
    dc_status = "PASS" if not dc_issues else "FAIL"
    overall = "PASS" if (ev_status == rs_status == dc_status == "PASS") else "FAIL"

    all_issues = ev_issues + rs_issues + dc_issues
    if all_issues:
        reason = "; ".join(all_issues)
    else:
        alloc_cnt = len(parsed_row["allocations_json"])
        unalloc = parsed_row["unallocated_budget_usd"]
        reason = (
            f"Verified brief={req.campaign_id}, cutoff<={req.as_of}, {len(got_map)} eligible metric pairs, "
            f"{alloc_cnt} allocation(s), ${unalloc:g} unallocated."
        )

    steps = (
        f"mode={mode}, scopes={trace['scopes_eligible']}/{trace['scopes_total']}, "
        f"delivs={trace['deliveries_by_cutoff']}, allocs={trace['allocations_count']}"
        if trace
        else f"scopes={sum(1 for s in scopes if s.eligible == 1)}/{len(scopes)}"
    )
    return {
        "case_id": cid,
        "campaign_id": req.campaign_id,
        "decision_mode": mode,
        "evidence": ev_status,
        "reasoning": rs_status,
        "decision": dc_status,
        "verdict": overall,
        "reason": reason,
        "steps": steps,
    }


def _write_evaluation_md(
    path: Path,
    verdicts: list[dict[str, Any]],
    pass_cnt: int,
    fail_cnt: int,
    mode_counts: Counter[str],
    output_csv: Path,
    traces_jsonl: Path,
) -> None:
    lines = [
        "# Scored Run Evaluation Report",
        "",
        "## Summary",
        "",
        f"- **Evaluated Output:** `{output_csv.name}`",
        f"- **Trace Log:** `{traces_jsonl.name}`",
        f"- **Total Scored Cases:** {len(verdicts)}",
        f"- **PASS:** {pass_cnt}",
        f"- **FAIL:** {fail_cnt}",
        f"- **OpenAI-Assisted Decisions (`openai_assisted`):** {mode_counts.get('openai_assisted', 0)}",
        f"- **Deterministic Fallback Decisions (`deterministic_fallback`):** {mode_counts.get('deterministic_fallback', 0)}",
        f"- **Deterministic-Only Decisions (`deterministic_only`):** {mode_counts.get('deterministic_only', 0)}",
        "",
        "## Evaluation Criteria Checked per Case",
        "",
        "1. **Evidence:** Relevant campaign brief retrieved, `case_scopes` matched to `case_id`, and all cited deliveries, outcome snapshots, secondary snapshots, ad limits, A/B comparisons, and video segments satisfy `reported_on <= as_of` / `delivery_date <= as_of`.",
        "2. **Reasoning:** Primary and secondary metrics recomputed from latest pre-cutoff SQLite snapshots; creative media files verified on disk; proposed test cost/budget feasibility verified against `unallocated_budget_usd`.",
        "3. **Decision:** Budget reconciled (`sum(allocation_usd) + unallocated_budget_usd == budget_usd`), all funded scopes `eligible == 1`, scope & ad spend caps respected, creative eligibility satisfied, and secondary metric constraints met (`meets_limit == true`).",
        "",
        "## Per-Case Verdicts (All 500 Scored Requests)",
        "",
        "| case_id | campaign_id | Mode | Evidence | Reasoning | Decision | Verdict | Relevant Steps | Reason |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for v in verdicts:
        safe_reason = v["reason"].replace("|", "\\|")
        lines.append(
            f"| {v['case_id']} | {v['campaign_id']} | {v['decision_mode']} | {v['evidence']} | {v['reasoning']} | "
            f"{v['decision']} | **{v['verdict']}** | {v['steps']} | {safe_reason} |"
        )
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    repo_root = CODE_DIR.parent
    parser = argparse.ArgumentParser(description="Evaluate 500-case output.csv and traces.")
    parser.add_argument("--dataset-dir", type=Path, default=repo_root / "dataset")
    parser.add_argument("--requests-file", default="marketing_requests.csv")
    parser.add_argument("--output", type=Path, default=repo_root / "output.csv")
    parser.add_argument("--traces", type=Path, default=EVAL_DIR / "scored_traces.jsonl")
    parser.add_argument("--report", type=Path, default=EVAL_DIR / "evaluation.md")
    args = parser.parse_args()
    return evaluate_run(args.dataset_dir, args.requests_file, args.output, args.traces, args.report)


if __name__ == "__main__":
    raise SystemExit(main())
