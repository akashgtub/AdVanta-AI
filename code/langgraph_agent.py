"""LangGraph workflow orchestrating grounded LLM reasoning + deterministic decision core."""

from __future__ import annotations

import time
from typing import Any

from langgraph.graph import END, StateGraph

from context_loader import DatasetContext
from creative_catalog import inspect_media_file
from decision_engine import (
    _allocate_budget,
    _build_creative_recommendations,
    _build_evidence_refs,
    _build_rationale,
    _clean_num,
    _inspect_reference_delivery,
)
from decision_intelligence import build_decision_intelligence_brief
from evidence_registry import build_canonical_evidence_registry
from evidence_resolver import (
    get_case_scopes,
    get_deliveries_for_scopes,
    get_latest_ad_limits,
    get_latest_outcome_reports,
    get_latest_secondary_reports,
    get_video_segments,
)
from experiment_analyst import analyze_completed_ab_tests, build_proposed_test
from graph_state import AgentState
from metric_calculator import compute_case_performances
from models import MarketingRequest
from openai_client import StructuredLLMProvider, deterministic_understanding_fallback
from policies import extract_request_policy
from strategic_engine import build_strategic_summary
from validator import validate_case_row


def build_marketing_graph(ctx: DatasetContext, llm_client: StructuredLLMProvider):
    """Compile the 8-node LangGraph workflow with zero duplicate SQLite queries and full observability."""

    def request_understanding_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        req = state.request
        brief = ctx.briefs.get(req.campaign_id)
        policy_profile = extract_request_policy(req)
        parsed, status, tok = llm_client.understand_request(req)
        mode = (
            "openai_assisted"
            if status in {"openai_ok", "openai_cached"}
            else (
                "deterministic_only"
                if status in {"deterministic_only", "deterministic_fast_path"}
                else "deterministic_fallback"
            )
        )
        merged_tok = dict(state.token_usage)
        for k, v in tok.items():
            merged_tok[k] = merged_tok.get(k, 0) + v
        timings = dict(state.node_timings_ms)
        timings["request_understanding"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "brief": brief,
            "policy_profile": policy_profile,
            "request_understanding": parsed,
            "llm_status": status,
            "decision_mode": mode,
            "token_usage": merged_tok,
            "node_timings_ms": timings,
            "node_history": [*state.node_history, "request_understanding"],
        }

    def fallback_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        req = state.request
        understanding = state.request_understanding or deterministic_understanding_fallback(req)
        updates: dict[str, Any] = {
            "request_understanding": understanding,
            "fallback_applied": True,
            "node_history": [*state.node_history, "fallback"],
        }
        if state.decision_mode != "deterministic_only":
            updates["decision_mode"] = "deterministic_fallback"
        # Post-validation recovery path (distinct from initial fast-path routing)
        if state.output_row and state.base_rationale:
            reverted = dict(state.output_row)
            reverted["rationale"] = state.base_rationale
            updates["final_rationale"] = state.base_rationale
            updates["output_row"] = reverted
            updates["recovery_attempted"] = True
            updates["validation_errors"] = validate_case_row(
                ctx,
                req,
                reverted,
                preloaded_scopes=state.scopes if "evidence_retrieval" in state.node_history else None,
                preloaded_limits=state.resolved_ad_limits if "evidence_retrieval" in state.node_history else None,
            )
        timings = dict(state.node_timings_ms)
        timings["fallback"] = round((time.perf_counter() - t0) * 1000.0, 3)
        updates["node_timings_ms"] = timings
        return updates

    def evidence_retrieval_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        req = state.request
        scopes = get_case_scopes(ctx, req.case_id)
        scope_ids = [s.scope_id for s in scopes]
        deliveries = get_deliveries_for_scopes(ctx, scope_ids, req.as_of)
        deliv_ids = [d.delivery_id for d in deliveries]
        resolved_outcomes = get_latest_outcome_reports(ctx, deliv_ids, req.as_of)
        resolved_secondary = get_latest_secondary_reports(ctx, deliv_ids, req.as_of)
        resolved_ad_limits = get_latest_ad_limits(ctx, scope_ids, req.as_of)
        resolved_video_segments = (
            get_video_segments(ctx, deliv_ids, req.as_of)
            if (state.policy_profile and state.policy_profile.wants_video_timestamp)
            else {}
        )
        ref_deliv = _inspect_reference_delivery(ctx, req)
        timings = dict(state.node_timings_ms)
        timings["evidence_retrieval"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "scopes": scopes,
            "deliveries": deliveries,
            "resolved_outcomes": resolved_outcomes,
            "resolved_secondary": resolved_secondary,
            "resolved_ad_limits": resolved_ad_limits,
            "resolved_video_segments": resolved_video_segments,
            "ref_deliv_info": ref_deliv,
            "node_timings_ms": timings,
            "node_history": [*state.node_history, "evidence_retrieval"],
        }

    def performance_analysis_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        req = state.request
        perfs = compute_case_performances(
            ctx,
            req,
            state.scopes,
            preloaded_deliveries=state.deliveries,
            preloaded_outcomes=state.resolved_outcomes,
            preloaded_secondary=state.resolved_secondary,
            preloaded_limits=state.resolved_ad_limits,
        )
        media_inspections: dict[str, dict[str, Any]] = {}
        for p in perfs:
            if p.scope.eligible == 1:
                for mp in p.ad.media_paths:
                    if mp not in media_inspections:
                        media_inspections[mp] = inspect_media_file(str(ctx.dataset_dir), mp)
        timings = dict(state.node_timings_ms)
        timings["performance_analysis"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "perfs": perfs,
            "media_inspections": media_inspections,
            "node_timings_ms": timings,
            "node_history": [*state.node_history, "performance_analysis"],
        }

    def decision_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        allocations, unallocated_usd, alloc_notes = _allocate_budget(state.request, state.perfs)
        timings = dict(state.node_timings_ms)
        timings["decision"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "allocations": allocations,
            "unallocated_budget_usd": float(unallocated_usd),
            "alloc_notes": alloc_notes,
            "node_timings_ms": timings,
            "node_history": [*state.node_history, "decision"],
        }

    def creative_analysis_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        req = state.request
        crecs, crefs = _build_creative_recommendations(
            ctx,
            req,
            state.perfs,
            state.allocations,
            state.media_inspections,
            policy=state.policy_profile,
            preloaded_video_segments=state.resolved_video_segments or None,
        )
        cexp = None
        tok_update = dict(state.token_usage)
        evidence_packet = ""
        if crecs:
            rec0 = crecs[0]
            alloc_summary = ", ".join(
                f"{a['ad_variant_id']}={a['allocation_usd']}" for a in state.allocations
            ) or "none"
            evidence_packet = (
                f"ad_variant_id={rec0.get('ad_variant_id')}; element={rec0.get('element')}; "
                f"reference={rec0.get('reference')}; proposed_change={rec0.get('proposed_change')}; "
                f"reason={rec0.get('reason')}; source_id={rec0.get('source_id')}; "
                f"allocations={alloc_summary}; unallocated=${state.unallocated_budget_usd:g}"
            )
            cexp, c_status, c_tok = llm_client.refine_creative_explanation(req, crecs, evidence_packet)
            for k, v in c_tok.items():
                tok_update[k] = tok_update.get(k, 0) + v
            if c_status in {"openai_ok", "openai_cached"} and cexp is not None:
                crecs = [dict(c) for c in crecs]
                crecs[0]["reason"] = f"{crecs[0].get('reason', '')} {cexp.creative_interpretation}".strip()
        timings = dict(state.node_timings_ms)
        timings["creative_analysis"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "creative_recommendations": crecs,
            "creative_refs": crefs,
            "creative_explanation": cexp,
            "evidence_packet": evidence_packet,
            "token_usage": tok_update,
            "node_timings_ms": timings,
            "node_history": [*state.node_history, "creative_analysis"],
        }

    def experiment_analysis_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        req = state.request
        analyzed, ab_refs = analyze_completed_ab_tests(
            ctx,
            req,
            state.deliveries,
            preloaded_outcomes=state.resolved_outcomes,
            preloaded_secondary=state.resolved_secondary,
            preloaded_video_segments=state.resolved_video_segments or None,
        )
        base_ad_id = (
            state.allocations[0]["ad_variant_id"]
            if state.allocations
            else (
                state.creative_recommendations[0]["ad_variant_id"]
                if state.creative_recommendations
                else None
            )
        )
        proposed, prop_refs = build_proposed_test(
            ctx=ctx,
            req=req,
            perfs=state.perfs,
            allocations=state.allocations,
            unallocated_usd=state.unallocated_budget_usd,
            base_ad_id=base_ad_id,
            creative_rec=state.creative_recommendations[0] if state.creative_recommendations else None,
        )
        comparisons = list(analyzed)
        if proposed is not None:
            comparisons.append(proposed)

        evidence_refs = _build_evidence_refs(
            req=req,
            perfs=state.perfs,
            allocations=state.allocations,
            ab_refs=ab_refs,
            creative_refs=state.creative_refs,
            prop_refs=prop_refs,
            ref_deliv_info=state.ref_deliv_info,
        )
        base_rationale = _build_rationale(
            req=req,
            perfs=state.perfs,
            allocations=state.allocations,
            unallocated_usd=state.unallocated_budget_usd,
            alloc_notes=state.alloc_notes,
            comparisons=comparisons,
            creative_recs=state.creative_recommendations,
            ref_deliv_info=state.ref_deliv_info,
        )
        final_rationale = base_rationale
        if state.creative_explanation is not None and state.creative_explanation.grounded_rationale_addition:
            final_rationale = f"{base_rationale} {state.creative_explanation.grounded_rationale_addition}".strip()
        final_rationale = " ".join(final_rationale.splitlines()).strip()

        decision_metrics = [
            p.to_decision_metric_dict(include_counts=True)
            for p in state.perfs
            if p.scope.eligible == 1
        ]
        row = {
            "case_id": req.case_id,
            "allocations_json": state.allocations,
            "unallocated_budget_usd": _clean_num(state.unallocated_budget_usd),
            "decision_metrics_json": decision_metrics,
            "creative_recommendations_json": state.creative_recommendations,
            "comparisons_json": comparisons,
            "evidence_refs_json": evidence_refs,
            "rationale": final_rationale,
        }
        timings = dict(state.node_timings_ms)
        timings["experiment_analysis"] = round((time.perf_counter() - t0) * 1000.0, 3)
        intel_brief = build_decision_intelligence_brief(
            req=req,
            perfs=state.perfs,
            allocations=state.allocations,
            unallocated_usd=state.unallocated_budget_usd,
            comparisons=comparisons,
        )
        strat = build_strategic_summary(
            req=req,
            perfs=state.perfs,
            allocations=state.allocations,
            unallocated_usd=state.unallocated_budget_usd,
            evidence_refs=evidence_refs,
            validation_errors=[],
        )
        intel_ctx = {
            "calibrated_confidence": intel_brief.calibrated_confidence,
            "campaign_diagnosis": intel_brief.campaign_diagnosis,
            "risks": [r.model_dump() for r in intel_brief.risks],
            "statistical_status": strat["statistical_reliability"]["status"],
            "optimization_status": strat["constrained_optimization"]["status"],
        }
        pkt = build_canonical_evidence_registry(
            req=req,
            perfs=state.perfs,
            allocations=state.allocations,
            unallocated_usd=state.unallocated_budget_usd,
            creative_recs=state.creative_recommendations,
            comparisons=comparisons,
            evidence_refs=evidence_refs,
            intelligence_context=intel_ctx,
        )
        return {
            "analyzed_comparisons": analyzed,
            "ab_refs": ab_refs,
            "proposed_comparison": proposed,
            "prop_refs": prop_refs,
            "evidence_refs": evidence_refs,
            "base_rationale": base_rationale,
            "final_rationale": final_rationale,
            "output_row": row,
            "decision_intelligence": intel_brief.model_dump(),
            "strategic_summary": strat,
            "evidence_packet": pkt.compact_text,
            "node_timings_ms": timings,
            "node_history": [*state.node_history, "experiment_analysis"],
        }

    def evidence_reasoning_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        req = state.request
        row = dict(state.output_row)
        allowed_ids = {r["source_id"] for r in state.evidence_refs} | {req.case_id}
        has_inc = any(
            dm["primary"]["status"] in {"pending", "unavailable", "partial_window"}
            or dm["secondary"]["status"] in {"pending", "unavailable", "partial_window"}
            for dm in row.get("decision_metrics_json", [])
        )
        alloc_ids = {a["ad_variant_id"] for a in state.allocations}
        metric_ids = {p.ad_id for p in state.perfs if p.scope.eligible == 1}
        prov_map = {
            p.ad_id: [*p.outcome_report_ids, *p.secondary_report_ids, *([p.ad_limit.limit_id] if p.ad_limit else [])]
            for p in state.perfs
            if p.scope.eligible == 1
        }
        derived_metrics = [
            {
                "ad_variant_id": p.ad_id,
                "scope_id": p.scope.scope_id,
                "spend_usd": p.spend_usd,
                "outcomes": p.qualifying_outcomes,
            }
            for p in state.perfs
            if p.scope.eligible == 1
        ]
        report, r_status, r_tok = llm_client.reason_with_evidence(
            req=req,
            evidence_packet=state.evidence_packet,
            allowed_source_ids=allowed_ids,
            allocations=state.allocations,
            has_incomplete_evidence=has_inc,
            allocation_ids=alloc_ids,
            metric_ids=metric_ids,
            provenance_map=prov_map,
            unallocated_usd=state.unallocated_budget_usd,
            derived_metrics=derived_metrics,
        )
        tok_update = dict(state.token_usage)
        for k, v in r_tok.items():
            tok_update[k] = tok_update.get(k, 0) + v
        outcome = getattr(llm_client, "last_validation_outcome", None)
        updates: dict[str, Any] = {
            "grounded_reasoning": report,
            "acceptance_status": outcome.status.value if outcome else r_status,
            "validation_diagnostics": [d.model_dump() for d in outcome.diagnostics] if outcome else [],
            "token_usage": tok_update,
            "node_history": [*state.node_history, "evidence_reasoning"],
        }
        if r_status in {"openai_ok", "openai_cached"} and report is not None:
            updates["decision_mode"] = "openai_assisted"
            if report.rationale_synthesis:
                row["rationale"] = f"{state.base_rationale} {report.rationale_synthesis}".strip()
                updates["final_rationale"] = row["rationale"]
                updates["output_row"] = row
        timings = dict(state.node_timings_ms)
        timings["evidence_reasoning"] = round((time.perf_counter() - t0) * 1000.0, 3)
        updates["node_timings_ms"] = timings
        return updates

    def validation_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        has_ev = "evidence_retrieval" in state.node_history
        errs = validate_case_row(
            ctx,
            state.request,
            state.output_row,
            preloaded_scopes=state.scopes if has_ev else None,
            preloaded_limits=state.resolved_ad_limits if has_ev else None,
        )
        timings = dict(state.node_timings_ms)
        timings["validation"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "validation_errors": errs,
            "node_timings_ms": timings,
            "node_history": [*state.node_history, "validation"],
        }

    def route_after_understanding(state: AgentState) -> str:
        if state.llm_status in {"openai_ok", "openai_cached"}:
            return "evidence_retrieval"
        return "fallback"

    def route_after_experiments(state: AgentState) -> str:
        if (
            llm_client.is_available()
            and state.llm_status in {"openai_ok", "openai_cached"}
            and state.policy_profile is not None
            and state.policy_profile.requires_llm_reasoning
            and state.creative_explanation is None
        ):
            return "evidence_reasoning"
        return "validation"

    def route_after_validation(state: AgentState) -> str:
        if state.validation_errors and not state.recovery_attempted:
            return "fallback"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("request_understanding", request_understanding_node)
    graph.add_node("fallback", fallback_node)
    graph.add_node("evidence_retrieval", evidence_retrieval_node)
    graph.add_node("performance_analysis", performance_analysis_node)
    graph.add_node("decision", decision_node)
    graph.add_node("creative_analysis", creative_analysis_node)
    graph.add_node("experiment_analysis", experiment_analysis_node)
    graph.add_node("evidence_reasoning", evidence_reasoning_node)
    graph.add_node("validation", validation_node)

    graph.set_entry_point("request_understanding")
    graph.add_conditional_edges(
        "request_understanding",
        route_after_understanding,
        {"evidence_retrieval": "evidence_retrieval", "fallback": "fallback"},
    )
    graph.add_edge("fallback", "evidence_retrieval")
    graph.add_edge("evidence_retrieval", "performance_analysis")
    graph.add_edge("performance_analysis", "decision")
    graph.add_edge("decision", "creative_analysis")
    graph.add_edge("creative_analysis", "experiment_analysis")
    graph.add_conditional_edges(
        "experiment_analysis",
        route_after_experiments,
        {"evidence_reasoning": "evidence_reasoning", "validation": "validation"},
    )
    graph.add_edge("evidence_reasoning", "validation")
    graph.add_conditional_edges(
        "validation",
        route_after_validation,
        {"fallback": "fallback", END: END},
    )
    return graph.compile()


def run_langgraph_case(compiled_graph: Any, req: MarketingRequest) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Invoke compiled LangGraph on one request and return (output_row, trace, validation_errors)."""
    final_state = compiled_graph.invoke(AgentState(request=req))
    trace = {
        "case_id": req.case_id,
        "campaign_id": req.campaign_id,
        "as_of": req.as_of,
        "brief_path": final_state["brief"].file_path if final_state.get("brief") else None,
        "decision_mode": final_state.get("decision_mode"),
        "llm_status": final_state.get("llm_status"),
        "fallback_applied": final_state.get("fallback_applied"),
        "recovery_attempted": final_state.get("recovery_attempted"),
        "policy_profile": (
            final_state["policy_profile"].model_dump()
            if final_state.get("policy_profile")
            else None
        ),
        "request_understanding": (
            final_state["request_understanding"].model_dump()
            if final_state.get("request_understanding")
            else None
        ),
        "decision_intelligence": final_state.get("decision_intelligence"),
        "strategic_summary": final_state.get("strategic_summary"),
        "grounded_reasoning": (
            final_state["grounded_reasoning"].model_dump()
            if final_state.get("grounded_reasoning")
            else None
        ),
        "acceptance_status": final_state.get("acceptance_status"),
        "validation_diagnostics": final_state.get("validation_diagnostics", []),
        "node_history": final_state.get("node_history", []),
        "node_timings_ms": final_state.get("node_timings_ms", {}),
        "token_usage": final_state.get("token_usage", {}),
        "scopes_total": len(final_state.get("scopes", [])),
        "scopes_eligible": sum(1 for s in final_state.get("scopes", []) if s.eligible == 1),
        "deliveries_by_cutoff": len(final_state.get("deliveries", [])),
        "media_inspected": list(final_state.get("media_inspections", {}).values()),
        "reference_extract": (
            final_state["ref_deliv_info"]["summary"]
            if final_state.get("ref_deliv_info")
            else None
        ),
        "allocations_count": len(final_state.get("allocations", [])),
        "unallocated_budget_usd": final_state["output_row"].get("unallocated_budget_usd"),
    }
    return final_state["output_row"], trace, final_state.get("validation_errors", [])
