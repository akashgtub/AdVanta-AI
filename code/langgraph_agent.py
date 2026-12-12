"""Minimal LangGraph workflow orchestrating OpenAI understanding + deterministic decision nodes."""

from __future__ import annotations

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
from evidence_resolver import get_case_scopes
from experiment_analyst import analyze_completed_ab_tests, build_proposed_test
from graph_state import AgentState
from metric_calculator import compute_case_performances
from models import MarketingRequest
from openai_client import OpenAIClient, deterministic_understanding_fallback
from validator import validate_case_row


def build_marketing_graph(ctx: DatasetContext, llm_client: OpenAIClient):
    """Compile a clean 8-node LangGraph workflow around existing deterministic modules."""

    def request_understanding_node(state: AgentState) -> dict[str, Any]:
        req = state.request
        brief = ctx.briefs.get(req.campaign_id)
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
        return {
            "brief": brief,
            "request_understanding": parsed,
            "llm_status": status,
            "decision_mode": mode,
            "token_usage": merged_tok,
            "node_history": [*state.node_history, "request_understanding"],
        }

    def fallback_node(state: AgentState) -> dict[str, Any]:
        req = state.request
        understanding = state.request_understanding or deterministic_understanding_fallback(req)
        updates: dict[str, Any] = {
            "request_understanding": understanding,
            "fallback_applied": True,
            "node_history": [*state.node_history, "fallback"],
        }
        if state.decision_mode != "deterministic_only":
            updates["decision_mode"] = "deterministic_fallback"
        if state.output_row and state.base_rationale:
            reverted = dict(state.output_row)
            reverted["rationale"] = state.base_rationale
            updates["final_rationale"] = state.base_rationale
            updates["output_row"] = reverted
            updates["validation_errors"] = validate_case_row(ctx, req, reverted)
        return updates

    def evidence_retrieval_node(state: AgentState) -> dict[str, Any]:
        req = state.request
        scopes = get_case_scopes(ctx, req.case_id)
        ref_deliv = _inspect_reference_delivery(ctx, req)
        return {
            "scopes": scopes,
            "ref_deliv_info": ref_deliv,
            "node_history": [*state.node_history, "evidence_retrieval"],
        }

    def performance_analysis_node(state: AgentState) -> dict[str, Any]:
        req = state.request
        perfs = compute_case_performances(ctx, req, state.scopes)
        deliveries = [d for p in perfs for d in p.deliveries]
        media_inspections: dict[str, dict[str, Any]] = {}
        for p in perfs:
            if p.scope.eligible == 1:
                for mp in p.ad.media_paths:
                    if mp not in media_inspections:
                        media_inspections[mp] = inspect_media_file(str(ctx.dataset_dir), mp)
        return {
            "perfs": perfs,
            "deliveries": deliveries,
            "media_inspections": media_inspections,
            "node_history": [*state.node_history, "performance_analysis"],
        }

    def decision_node(state: AgentState) -> dict[str, Any]:
        allocations, unallocated_usd, alloc_notes = _allocate_budget(state.request, state.perfs)
        return {
            "allocations": allocations,
            "unallocated_budget_usd": float(unallocated_usd),
            "alloc_notes": alloc_notes,
            "node_history": [*state.node_history, "decision"],
        }

    def creative_analysis_node(state: AgentState) -> dict[str, Any]:
        req = state.request
        crecs, crefs = _build_creative_recommendations(
            ctx, req, state.perfs, state.allocations, state.media_inspections
        )
        cexp = None
        tok_update = dict(state.token_usage)
        if crecs:
            rec0 = crecs[0]
            verified_fact = (
                f"ad_variant_id={rec0.get('ad_variant_id')}; element={rec0.get('element')}; "
                f"reference={rec0.get('reference')}; proposed_change={rec0.get('proposed_change')}; "
                f"reason={rec0.get('reason')}; source_id={rec0.get('source_id')}"
            )
            cexp, c_status, c_tok = llm_client.refine_creative_explanation(req, crecs, verified_fact)
            for k, v in c_tok.items():
                tok_update[k] = tok_update.get(k, 0) + v
            if c_status in {"openai_ok", "openai_cached"} and cexp is not None:
                crecs = [dict(c) for c in crecs]
                crecs[0]["reason"] = f"{crecs[0].get('reason', '')} {cexp.creative_interpretation}".strip()
        return {
            "creative_recommendations": crecs,
            "creative_refs": crefs,
            "creative_explanation": cexp,
            "token_usage": tok_update,
            "node_history": [*state.node_history, "creative_analysis"],
        }

    def experiment_analysis_node(state: AgentState) -> dict[str, Any]:
        req = state.request
        analyzed, ab_refs = analyze_completed_ab_tests(ctx, req, state.deliveries)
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
        return {
            "analyzed_comparisons": analyzed,
            "ab_refs": ab_refs,
            "proposed_comparison": proposed,
            "prop_refs": prop_refs,
            "evidence_refs": evidence_refs,
            "base_rationale": base_rationale,
            "final_rationale": final_rationale,
            "output_row": row,
            "node_history": [*state.node_history, "experiment_analysis"],
        }

    def validation_node(state: AgentState) -> dict[str, Any]:
        errs = validate_case_row(ctx, state.request, state.output_row)
        return {
            "validation_errors": errs,
            "node_history": [*state.node_history, "validation"],
        }

    def route_after_understanding(state: AgentState) -> str:
        if state.llm_status in {"openai_ok", "openai_cached"}:
            return "evidence_retrieval"
        return "fallback"

    def route_after_validation(state: AgentState) -> str:
        if state.validation_errors and not state.fallback_applied:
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
    graph.add_edge("experiment_analysis", "validation")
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
        "request_understanding": (
            final_state["request_understanding"].model_dump()
            if final_state.get("request_understanding")
            else None
        ),
        "node_history": final_state.get("node_history", []),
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
