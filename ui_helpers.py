"""Read-only Streamlit adapter around the deterministic LangGraph marketing agent.

Strictly offline: disables LLM calls (enable_llm=False, api_key=""), never
modifies dataset/, output.csv, or evaluation artifacts, and never exposes secrets.
"""

from __future__ import annotations

import csv
import io
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent
CODE_DIR = REPO_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import DEFAULT_MODEL_CONFIG
from context_loader import DatasetContext
from evidence_resolver import get_case_scopes
from langgraph_agent import build_marketing_graph, run_langgraph_case
from main import serialize_row
from models import MarketingRequest
from openai_client import OpenAIClient
from validator import REQUIRED_COLUMNS

VALID_OBJECTIVES = ("cost_per_outcome", "net_value", "max_confirmed_outcomes")


def get_offline_engine(dataset_dir: Path | None = None) -> tuple[DatasetContext, Any]:
    """Create a strictly offline DatasetContext and compiled LangGraph (0 API calls)."""
    ds_path = dataset_dir or (REPO_ROOT / "dataset")
    ctx = DatasetContext(ds_path)
    cfg = replace(DEFAULT_MODEL_CONFIG, enable_llm=False, enable_rationale_refinement=False)
    llm_client = OpenAIClient(cfg, api_key="")
    graph = build_marketing_graph(ctx, llm_client)
    return ctx, graph


def load_system_overview(dataset_dir: Path | None = None) -> dict[str, Any]:
    """Return read-only dataset and artifact status metrics."""
    ctx, _ = get_offline_engine(dataset_dir)
    try:
        scored_reqs = ctx.load_requests("marketing_requests.csv")
        sample_reqs = ctx.load_requests("sample_marketing_requests.csv")
        return {
            "scored_cases": len(scored_reqs),
            "sample_cases": len(sample_reqs),
            "campaign_briefs": len(ctx.briefs),
            "ads_catalog": len(ctx.ads),
            "output_csv_exists": (REPO_ROOT / "output.csv").exists(),
            "llm_mode": "Disabled (Deterministic Offline · $0.00 Live Spend)",
        }
    finally:
        ctx.close()


def list_case_requests(
    requests_file: str = "marketing_requests.csv",
    dataset_dir: Path | None = None,
) -> list[MarketingRequest]:
    """Load requests from dataset/ without mutating any files."""
    ctx, _ = get_offline_engine(dataset_dir)
    try:
        return ctx.load_requests(requests_file)
    finally:
        ctx.close()


def run_case_for_ui(
    case_id: str,
    requests_file: str = "marketing_requests.csv",
    *,
    objective_override: Optional[str] = None,
    budget_override: Optional[float] = None,
    secondary_limit_override: Optional[float] = None,
    question_override: Optional[str] = None,
    dataset_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute one dataset case or in-memory what-if simulation through LangGraph."""
    ctx, graph = get_offline_engine(dataset_dir)
    try:
        reqs = {r.case_id: r for r in ctx.load_requests(requests_file)}
        if case_id not in reqs:
            raise ValueError(f"Unknown case_id: {case_id}")
        base_req = reqs[case_id]

        is_simulation = False
        eff_req = base_req

        if objective_override is not None and objective_override != base_req.objective:
            if objective_override not in VALID_OBJECTIVES:
                raise ValueError(f"Invalid objective: {objective_override}")
            eff_req = replace(eff_req, objective=objective_override)
            is_simulation = True

        if budget_override is not None and abs(float(budget_override) - base_req.budget_usd) > 1e-9:
            if float(budget_override) < 0:
                raise ValueError("Budget must be non-negative (>= $0.00).")
            eff_req = replace(eff_req, budget_usd=float(budget_override))
            is_simulation = True

        if (
            secondary_limit_override is not None
            and abs(float(secondary_limit_override) - base_req.secondary_limit_pct) > 1e-9
        ):
            if float(secondary_limit_override) < 0 or float(secondary_limit_override) > 100:
                raise ValueError("Secondary limit percentage must be between 0 and 100.")
            eff_req = replace(eff_req, secondary_limit_pct=float(secondary_limit_override))
            is_simulation = True

        if question_override is not None and question_override.strip() and question_override.strip() != base_req.question:
            eff_req = replace(eff_req, question=question_override.strip())
            is_simulation = True

        row, trace, val_errs = run_langgraph_case(graph, eff_req)
        scopes = {s.scope_id: s for s in get_case_scopes(ctx, eff_req.case_id)}
        brief = ctx.briefs.get(eff_req.campaign_id)

        channel_rows: list[dict[str, Any]] = []
        total_allocated = 0.0
        for alloc in row["allocations_json"]:
            sid = alloc["scope"]["scope_id"]
            amt = float(alloc["allocation_usd"])
            total_allocated += amt
            sc = scopes.get(sid)
            channel_rows.append(
                {
                    "ad_variant_id": alloc["ad_variant_id"],
                    "scope_id": sid,
                    "platform": sc.platform if sc else "N/A",
                    "channel": sc.channel if sc else "N/A",
                    "country": sc.country if sc else "N/A",
                    "region": (sc.region or "All") if sc else "N/A",
                    "audience": sc.audience if sc else "N/A",
                    "allocation_usd": amt,
                }
            )

        csv_buf = io.StringIO()
        writer = csv.writer(csv_buf, lineterminator="\n")
        writer.writerow(REQUIRED_COLUMNS)
        writer.writerow(serialize_row(row))

        json_payload = json.dumps(
            {
                "is_simulation": is_simulation,
                "request": asdict(eff_req),
                "output_row": row,
                "trace": trace,
                "validation_errors": val_errs,
            },
            indent=2,
            ensure_ascii=False,
        )

        return {
            "is_simulation": is_simulation,
            "request": eff_req,
            "brief_title": brief.title if brief else eff_req.campaign_id,
            "brief_about": brief.about if brief else "Campaign brief not found.",
            "row": row,
            "trace": trace,
            "validation_errors": val_errs,
            "channel_allocations": channel_rows,
            "total_allocated_usd": round(total_allocated, 2),
            "unallocated_budget_usd": float(row["unallocated_budget_usd"]),
            "csv_text": csv_buf.getvalue(),
            "json_text": json_payload,
        }
    finally:
        ctx.close()
