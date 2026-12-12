"""Independent end-to-end evaluator for all 500 scored requests.

Independently queries the raw SQLite tables (`case_scopes`, `delivery_report`,
`outcome_reports`, `secondary_reports`, `ad_limits`, `ab_tests`,
`video_segment_metrics`, `ads`) without calling the agent's metric or evidence
modules as an oracle.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
CODE_DIR = EVAL_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from context_loader import DatasetContext
from creative_catalog import evaluate_creative_eligibility
from models import AdLimitRecord, MarketingRequest
from validator import REQUIRED_COLUMNS, validate_case_row


def _eval_operator(val: float, op: str, limit: float) -> bool:
    if op == "<=":
        return val <= limit + 1e-9
    if op == "<":
        return val < limit - 1e-9
    if op == ">=":
        return val >= limit - 1e-9
    if op == ">":
        return val > limit + 1e-9
    raise ValueError(f"Unsupported secondary operator: {op}")


def _verify_source_id_exists(ctx: DatasetContext, req: MarketingRequest, sid: str) -> str | None:
    """Verify a cited source_id exists and respects as_of cutoff; return error string or None."""
    if not sid:
        return "Empty source_id"
    if sid.startswith("outcome-report_"):
        r = ctx.conn("outcome_reports").execute(
            "SELECT reported_on FROM outcome_reports WHERE report_id = ?", (sid,)
        ).fetchone()
        if not r or r["reported_on"] > req.as_of:
            return f"Cited outcome report {sid} invalid or post-cutoff"
    elif sid.startswith("secondary-report_"):
        r = ctx.conn("secondary_reports").execute(
            "SELECT reported_on FROM secondary_reports WHERE report_id = ?", (sid,)
        ).fetchone()
        if not r or r["reported_on"] > req.as_of:
            return f"Cited secondary report {sid} invalid or post-cutoff"
    elif sid.startswith("ad-limit_"):
        r = ctx.conn("ad_limits").execute(
            "SELECT reported_on FROM ad_limits WHERE limit_id = ?", (sid,)
        ).fetchone()
        if not r or r["reported_on"] > req.as_of:
            return f"Cited ad_limit {sid} invalid or post-cutoff"
    elif sid.startswith("delivery_"):
        r = ctx.conn("delivery_report").execute(
            "SELECT delivery_date FROM delivery_report WHERE delivery_id = ?", (sid,)
        ).fetchone()
        if not r or r["delivery_date"] > req.as_of:
            return f"Cited delivery {sid} invalid or post-cutoff"
    elif sid.startswith("ab-test_"):
        r = ctx.conn("ab_tests").execute(
            "SELECT MAX(reported_on) AS mx FROM ab_tests WHERE comparison_id = ?", (sid,)
        ).fetchone()
        if not r or not r["mx"] or r["mx"] > req.as_of:
            return f"Cited ab_test {sid} invalid or post-cutoff"
    elif sid.startswith("video-segment_"):
        r = ctx.conn("video_segment_metrics").execute(
            "SELECT reported_on FROM video_segment_metrics WHERE segment_report_id = ?", (sid,)
        ).fetchone()
        if not r or r["reported_on"] > req.as_of:
            return f"Cited video_segment {sid} invalid or post-cutoff"
    elif sid.startswith("ad_"):
        r = ctx.conn("ads").execute("SELECT ad_id FROM ads WHERE ad_id = ?", (sid,)).fetchone()
        if not r:
            return f"Cited ad {sid} missing from ads.sqlite"
    elif sid.startswith("scope_"):
        r = ctx.conn("case_scopes").execute(
            "SELECT scope_id FROM case_scopes WHERE scope_id = ?", (sid,)
        ).fetchone()
        if not r:
            return f"Cited scope {sid} missing from case_scopes.sqlite"
    elif sid != req.case_id and not sid.startswith("campaign_"):
        return f"Unrecognized source_id format: {sid}"
    return None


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

    # 1. Independent SQLite Evidence Audit (brief, raw scopes, strict as_of on all cited source_ids)
    if req.campaign_id not in ctx.briefs:
        ev_issues.append("Campaign brief missing")
    if trace is not None and not trace.get("brief_path"):
        ev_issues.append("Trace did not record brief retrieval")

    scope_rows = ctx.conn("case_scopes").execute(
        "SELECT scope_id, eligible, max_spend_usd FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
        (cid,),
    ).fetchall()
    scope_by_id = {r["scope_id"]: r for r in scope_rows}
    eligible_scope_ids = [r["scope_id"] for r in scope_rows if r["eligible"] == 1]

    for ref in parsed_row["evidence_refs_json"]:
        err = _verify_source_id_exists(ctx, req, ref.get("source_id", ""))
        if err:
            ev_issues.append(err)

    # 2. Independent SQLite Delivery, Outcome, Secondary & Ad-Limit Re-computation
    deliv_rows = []
    if eligible_scope_ids:
        ph = ",".join("?" * len(eligible_scope_ids))
        deliv_rows = ctx.conn("delivery_report").execute(
            f"""
            SELECT delivery_id, scope_id, ad_id, delivery_date, spend_usd
            FROM delivery_report
            WHERE scope_id IN ({ph}) AND delivery_date <= ?
            ORDER BY delivery_id ASC
            """,
            [*eligible_scope_ids, req.as_of],
        ).fetchall()

    delivs_by_pair: dict[tuple[str, str], list[Any]] = {}
    all_deliv_ids: list[str] = []
    for dr in deliv_rows:
        delivs_by_pair.setdefault((dr["ad_id"], dr["scope_id"]), []).append(dr)
        all_deliv_ids.append(dr["delivery_id"])

    latest_outcomes: dict[tuple[str, str], Any] = {}
    latest_secondary: dict[tuple[str, str], Any] = {}
    if all_deliv_ids:
        dph = ",".join("?" * len(all_deliv_ids))
        for orow in ctx.conn("outcome_reports").execute(
            f"""
            SELECT report_id, delivery_id, event, stage, count, reported_on, settles_on, measurement_definition
            FROM outcome_reports
            WHERE delivery_id IN ({dph}) AND reported_on <= ?
            ORDER BY reported_on ASC, report_id ASC
            """,
            [*all_deliv_ids, req.as_of],
        ).fetchall():
            latest_outcomes[(orow["delivery_id"], orow["event"])] = orow

        for srow in ctx.conn("secondary_reports").execute(
            f"""
            SELECT report_id, delivery_id, metric, numerator, denominator, reported_on, settles_on
            FROM secondary_reports
            WHERE delivery_id IN ({dph}) AND reported_on <= ?
            ORDER BY reported_on ASC, report_id ASC
            """,
            [*all_deliv_ids, req.as_of],
        ).fetchall():
            latest_secondary[(srow["delivery_id"], srow["metric"])] = srow

    got_map = {
        (dm["ad_variant_id"], dm["scope"]["scope_id"]): dm
        for dm in parsed_row["decision_metrics_json"]
    }

    if set(delivs_by_pair.keys()) != set(got_map.keys()):
        rs_issues.append("decision_metrics_json key set differs from raw eligible deliveries")
    else:
        for pair, dlist in delivs_by_pair.items():
            dm = got_map[pair]
            raw_spend = sum(float(d["spend_usd"]) for d in dlist)
            if abs(float(dm.get("spend_usd", -1)) - raw_spend) > 1e-2:
                rs_issues.append(f"Spend mismatch on {pair}: got {dm.get('spend_usd')} vs raw {raw_spend}")

            out_recs = [
                latest_outcomes[(d["delivery_id"], req.success_event)]
                for d in dlist
                if (d["delivery_id"], req.success_event) in latest_outcomes
            ]
            if dm["primary"]["status"] == "confirmed":
                if not out_recs or any(r["count"] is None or r["stage"] != "outcome" for r in out_recs):
                    rs_issues.append(f"Primary marked confirmed without settled outcome counts on {pair}")
                else:
                    raw_outcomes = sum(int(r["count"]) for r in out_recs)
                    if dm.get("qualifying_outcomes") != raw_outcomes:
                        rs_issues.append(
                            f"Outcome count mismatch on {pair}: got {dm.get('qualifying_outcomes')} vs raw {raw_outcomes}"
                        )
                    elif req.objective == "cost_per_outcome" and raw_outcomes > 0:
                        exp_cpo = round(raw_spend / raw_outcomes, 2)
                        if abs(float(dm["primary"]["value"]) - exp_cpo) > 0.02:
                            rs_issues.append(f"CPO mismatch on {pair}: {dm['primary']['value']} vs {exp_cpo}")
                    elif req.objective == "max_confirmed_outcomes":
                        if dm["primary"]["value"] != raw_outcomes:
                            rs_issues.append(f"Max outcomes value mismatch on {pair}")
            elif out_recs and any(r["count"] is None for r in out_recs):
                if dm["primary"]["value"] is not None:
                    rs_issues.append(f"Pending/missing outcome coerced to numeric value on {pair}")

            sec_recs = [
                latest_secondary[(d["delivery_id"], req.secondary_metric)]
                for d in dlist
                if (d["delivery_id"], req.secondary_metric) in latest_secondary
            ]
            if dm["secondary"]["status"] == "confirmed":
                if not sec_recs:
                    rs_issues.append(f"Secondary marked confirmed without pre-cutoff record on {pair}")
                else:
                    raw_num = sum(int(r["numerator"] or 0) for r in sec_recs)
                    raw_den = sum(int(r["denominator"] or 0) for r in sec_recs)
                    if dm["secondary"].get("numerator") != raw_num or dm["secondary"].get("denominator") != raw_den:
                        rs_issues.append(f"Secondary num/den mismatch on {pair}")
                    elif raw_den > 0:
                        exp_pct = round(100.0 * raw_num / raw_den, 2)
                        if abs(float(dm["secondary"]["value"]) - exp_pct) > 0.02:
                            rs_issues.append(f"Secondary rate mismatch on {pair}: {dm['secondary']['value']} vs {exp_pct}")
                        exp_meets = _eval_operator(exp_pct, req.secondary_operator, req.secondary_limit_pct)
                        if dm["secondary"].get("meets_limit") != exp_meets:
                            rs_issues.append(f"Secondary meets_limit mismatch on {pair}")

    # 3. Independent Creative source_id + media disk check
    for crec in parsed_row["creative_recommendations_json"]:
        src_err = _verify_source_id_exists(ctx, req, crec.get("source_id", ""))
        if src_err:
            rs_issues.append(f"Creative recommendation {src_err}")
        aid = crec.get("ad_variant_id")
        if aid and aid in ctx.ads:
            for mp in ctx.ads[aid].media_paths:
                if not (ctx.dataset_dir / mp).exists():
                    rs_issues.append(f"Missing media asset {mp} for {aid}")

    # 4. Independent A/B comparison consistency & proposed test feasibility audit
    for comp in parsed_row["comparisons_json"]:
        if comp.get("status") == "analyzed":
            comp_id = comp.get("comparison_id", "")
            ab_rows = ctx.conn("ab_tests").execute(
                "SELECT arm_id, delivery_id, reported_on FROM ab_tests WHERE comparison_id = ? ORDER BY arm_id",
                (comp_id,),
            ).fetchall()
            if not ab_rows or any(r["reported_on"] > req.as_of for r in ab_rows):
                ev_issues.append(f"Analyzed A/B {comp_id} missing or post-cutoff")
            else:
                varied_l = {str(x).lower() for x in comp.get("varied", [])}
                hf_l = {str(x).lower() for x in comp.get("held_fixed", [])}
                if ("ad copy" in varied_l and "copy" in hf_l) or ("cta label" in varied_l and "cta" in hf_l):
                    rs_issues.append(f"A/B {comp_id} contradicts varied vs held_fixed")
                if len(comp.get("varied", [])) > 1 and "attribute performance to the full" not in comp.get("finding", "").lower():
                    rs_issues.append(f"A/B {comp_id} varied multiple elements without full-ad attribution caveat")
                arm_deliveries: dict[str, list[str]] = {}
                for ar in ab_rows:
                    arm_deliveries.setdefault(ar["arm_id"], []).append(ar["delivery_id"])
                for arm_id, dids in arm_deliveries.items():
                    arm_total = 0
                    all_ok = True
                    for did in dids:
                        o = ctx.conn("outcome_reports").execute(
                            """
                            SELECT count FROM outcome_reports
                            WHERE delivery_id = ? AND event = ? AND reported_on <= ?
                            ORDER BY reported_on DESC, report_id DESC LIMIT 1
                            """,
                            (did, req.success_event, req.as_of),
                        ).fetchone()
                        if not o or o["count"] is None:
                            all_ok = False
                            break
                        arm_total += int(o["count"])
                    if all_ok:
                        arm_pat = re.escape(arm_id) + r" \([^)]+\):\s*(\d+)\s+outcomes"
                        m_arm = re.search(arm_pat, comp.get("finding", ""))
                        if m_arm and int(m_arm.group(1)) != arm_total:
                            rs_issues.append(
                                f"A/B {comp_id} {arm_id} count {m_arm.group(1)} != raw {arm_total}"
                            )
        elif comp.get("status") == "proposed" and "estimated_cost_usd" in comp:
            if comp.get("available_for_test_usd") != parsed_row["unallocated_budget_usd"]:
                rs_issues.append("Proposed test available_for_test_usd != unallocated_budget_usd")
            expected_fit = (
                float(comp["available_for_test_usd"]) + 1e-9 >= float(comp["estimated_cost_usd"])
            )
            if comp.get("fits_budget") != expected_fit:
                rs_issues.append("Proposed test fits_budget boolean inconsistent")

    # 5. Independent Decision, Cap, Reconciliation & Creative Eligibility Checks
    dc_issues.extend(validate_case_row(ctx, req, parsed_row))

    # Independently check scope spend caps and latest ad_limits from raw SQLite
    latest_lim_by_pair: dict[tuple[str, str], AdLimitRecord] = {}
    if eligible_scope_ids:
        ph = ",".join("?" * len(eligible_scope_ids))
        grouped_lim: dict[tuple[str, str], list[AdLimitRecord]] = {}
        for lr in ctx.conn("ad_limits").execute(
            f"""
            SELECT limit_id, scope_id, ad_id, max_spend_usd, remaining_capacity, effective_on, reported_on, reason
            FROM ad_limits
            WHERE scope_id IN ({ph}) AND reported_on <= ?
            ORDER BY reported_on ASC, effective_on ASC, limit_id ASC
            """,
            [*eligible_scope_ids, req.as_of],
        ).fetchall():
            rec = AdLimitRecord(
                limit_id=lr["limit_id"],
                scope_id=lr["scope_id"],
                ad_id=lr["ad_id"],
                max_spend_usd=lr["max_spend_usd"],
                remaining_capacity=lr["remaining_capacity"],
                effective_on=lr["effective_on"],
                reported_on=lr["reported_on"],
                reason=lr["reason"] or "",
            )
            grouped_lim.setdefault((rec.scope_id, rec.ad_id), []).append(rec)
        for key, recs in grouped_lim.items():
            eff = [r for r in recs if r.effective_on <= req.as_of]
            latest_lim_by_pair[key] = eff[-1] if eff else recs[-1]

    spend_per_scope: dict[str, float] = {}
    for alloc in parsed_row["allocations_json"]:
        aid = alloc["ad_variant_id"]
        sid = alloc["scope"]["scope_id"]
        amt = float(alloc["allocation_usd"])
        spend_per_scope[sid] = spend_per_scope.get(sid, 0.0) + amt

        sc_row = scope_by_id.get(sid)
        if not sc_row or sc_row["eligible"] != 1:
            dc_issues.append(f"Allocated to ineligible/unknown scope {sid}")
        lim_rec = latest_lim_by_pair.get((sid, aid))
        if lim_rec and lim_rec.max_spend_usd is not None and amt > lim_rec.max_spend_usd + 1e-6:
            dc_issues.append(f"Allocation {amt} exceeds ad_limit {lim_rec.max_spend_usd} for {(aid, sid)}")
        ad_obj = ctx.ads.get(aid)
        if not ad_obj:
            dc_issues.append(f"Allocated unknown ad {aid}")
        else:
            cre_ok, cre_msg = evaluate_creative_eligibility(ad_obj, lim_rec, req.question)
            if not cre_ok:
                dc_issues.append(f"Allocated creative-ineligible {aid}: {cre_msg}")

    for sid, total_s in spend_per_scope.items():
        sc_row = scope_by_id.get(sid)
        if sc_row and sc_row["max_spend_usd"] is not None and total_s > float(sc_row["max_spend_usd"]) + 1e-6:
            dc_issues.append(f"Scope {sid} total {total_s} > cap {sc_row['max_spend_usd']}")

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
            f"Independently verified brief={req.campaign_id}, cutoff<={req.as_of}, "
            f"{len(got_map)} metric pairs, {alloc_cnt} allocation(s), ${unalloc:g} unallocated."
        )

    steps = (
        f"mode={mode}, scopes={trace['scopes_eligible']}/{trace['scopes_total']}, "
        f"delivs={trace['deliveries_by_cutoff']}, allocs={trace['allocations_count']}"
        if trace
        else f"scopes={len(eligible_scope_ids)}/{len(scope_rows)}"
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
        "2. **Reasoning:** Spend, outcome counts, secondary numerators/denominators, operators, A/B arm outcomes and varied/held-fixed consistency, creative `source_id`/media assets, and proposed test budget feasibility independently verified from raw SQLite tables.",
        "3. **Decision:** Budget reconciled (`sum(allocation_usd) + unallocated_budget_usd == budget_usd`), all funded scopes `eligible == 1`, raw scope & ad spend caps respected, creative eligibility satisfied, and secondary metric constraints met (`meets_limit == true`).",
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
