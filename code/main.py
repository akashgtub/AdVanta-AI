"""CLI entry point for the HackerRank Orchestrate December 2026 marketing agent."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

# Ensure `code/` directory is on sys.path regardless of working directory
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import DEFAULT_MODEL_CONFIG
from context_loader import DatasetContext
from langgraph_agent import build_marketing_graph, run_langgraph_case
from openai_client import LLMUsageTracker, OpenAIClient
from validator import REQUIRED_COLUMNS, validate_csv_file


def serialize_row(row: dict) -> list[str]:
    return [
        row["case_id"],
        json.dumps(row["allocations_json"], ensure_ascii=False, separators=(",", ":")),
        str(row["unallocated_budget_usd"]),
        json.dumps(row["decision_metrics_json"], ensure_ascii=False, separators=(",", ":")),
        json.dumps(row["creative_recommendations_json"], ensure_ascii=False, separators=(",", ":")),
        json.dumps(row["comparisons_json"], ensure_ascii=False, separators=(",", ":")),
        json.dumps(row["evidence_refs_json"], ensure_ascii=False, separators=(",", ":")),
        row["rationale"],
    ]


def run_pipeline(
    dataset_dir: Path,
    requests_file: str,
    output_csv: Path,
    traces_jsonl: Path,
    usage_report_md: Path | None = None,
    enable_llm: bool = True,
) -> int:
    t0 = time.perf_counter()
    cfg = replace(DEFAULT_MODEL_CONFIG, enable_llm=(DEFAULT_MODEL_CONFIG.enable_llm and enable_llm))
    ctx = DatasetContext(dataset_dir)
    llm_client = OpenAIClient(cfg)
    graph = build_marketing_graph(ctx, llm_client)
    mode_counts: Counter[str] = Counter()

    try:
        requests = ctx.load_requests(requests_file)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        traces_jsonl.parent.mkdir(parents=True, exist_ok=True)

        validation_errors: list[str] = []
        with (
            open(output_csv, "w", newline="", encoding="utf-8") as f_out,
            open(traces_jsonl, "w", encoding="utf-8") as f_tr,
        ):
            writer = csv.writer(f_out, lineterminator="\n")
            writer.writerow(REQUIRED_COLUMNS)
            for req in requests:
                row, trace, errs = run_langgraph_case(graph, req)
                mode_counts[trace.get("decision_mode") or "unknown"] += 1
                if errs:
                    validation_errors.extend([f"{req.case_id}: {e}" for e in errs])
                writer.writerow(serialize_row(row))
                f_tr.write(json.dumps(trace, ensure_ascii=False) + "\n")

        csv_errs = validate_csv_file(output_csv, requests)
        validation_errors.extend(csv_errs)
        elapsed = time.perf_counter() - t0

        if usage_report_md is not None:
            _write_usage_report(usage_report_md, len(requests), elapsed, output_csv, llm_client.usage, mode_counts)

        print(
            f"Processed {len(requests)} requests in {elapsed:.2f}s -> {output_csv} "
            f"(validation_errors={len(validation_errors)}, modes={dict(mode_counts)}, "
            f"openai_calls={llm_client.usage.calls_attempted}, cache_hits={llm_client.usage.cache_hits}, "
            f"skipped_selective={llm_client.usage.calls_skipped_selective}, "
            f"fallbacks={llm_client.usage.calls_fallback}, tokens={llm_client.usage.total_tokens}, "
            f"est_cost=${llm_client.usage.estimated_cost_usd:.4f}/${llm_client.usage.hard_budget_usd:.2f})"
        )
        if validation_errors:
            for e in validation_errors[:20]:
                print("  ERROR:", e)
            return 1
        return 0
    finally:
        ctx.close()


def _write_usage_report(
    path: Path,
    n_requests: int,
    elapsed_s: float,
    output_csv: Path,
    usage: LLMUsageTracker,
    mode_counts: Counter[str],
) -> None:
    avg_tokens = (usage.total_tokens / n_requests) if n_requests else 0.0
    fallback_detail = ", ".join(f"{k}={v}" for k, v in sorted(usage.fallback_reasons.items())) or "none"
    openai_assisted = mode_counts.get("openai_assisted", 0)
    det_fallback = mode_counts.get("deterministic_fallback", 0)
    det_only = mode_counts.get("deterministic_only", 0)
    cost_label = f"${usage.estimated_cost_usd:.4f} (ceiling: ${usage.hard_budget_usd:.2f}; protected reserve: ${usage.protected_reserve_usd:.2f})"

    content = f"""# Token Usage and Cost Report

## Execution Summary

- **Run Target:** `{output_csv}`
- **Requests Processed:** {n_requests}
- **Execution Mode:** LangGraph workflow (`request_understanding` -> `evidence_retrieval` -> `performance_analysis` -> `decision` -> `creative_analysis` -> `experiment_analysis` -> `validation` with conditional `fallback`)
- **Total Runtime:** {elapsed_s:.2f} seconds (LLM API latency: {usage.total_latency_s:.2f}s)
- **API Budget Guard:** Hard application limit `${usage.hard_budget_usd:.2f}` (preserving `${usage.protected_reserve_usd:.2f}` reserve); estimated spend `${usage.estimated_cost_usd:.4f}`, remaining `${usage.remaining_hard_budget_usd:.4f}`

## Decision Path Breakdown

| Decision Path | Request Count | Meaning |
| --- | ---: | --- |
| OpenAI-Assisted (`openai_assisted`) | {openai_assisted} | OpenAI extracted/verified request understanding or creative explanation backed by deterministic Python calculations |
| Deterministic Fallback (`deterministic_fallback`) | {det_fallback} | Handled smoothly via `fallback_node` on API timeout/error, budget guard, or invalid/ungrounded output |
| Deterministic Fast Path / Only (`deterministic_only`) | {det_only} | Processed directly by deterministic engine (`--no-llm` or selective routing when AI adds no value) |

## Model Breakdown

| Provider | Model Name | Calls Attempted | Calls Succeeded | Cache Hits | Selective Skips | Fallbacks | Input Tokens | Output Tokens | Total Tokens | Avg Tokens / Request | Estimated Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| {usage.provider} | `{usage.model_name or 'N/A'}` | {usage.calls_attempted} | {usage.calls_succeeded} | {usage.cache_hits} | {usage.calls_skipped_selective} | {usage.calls_fallback} | {usage.input_tokens} | {usage.output_tokens} | {usage.total_tokens} | {avg_tokens:.2f} | {cost_label} |

## Totals

- **Total Model Calls Attempted:** {usage.calls_attempted} (request understanding: {usage.understanding_calls}, creative explanation: {usage.creative_calls})
- **Total Model Calls Succeeded:** {usage.calls_succeeded}
- **Cache Hits (identical requests/creatives reused):** {usage.cache_hits}
- **Selective Skips (deterministic fast path):** {usage.calls_skipped_selective}
- **Fallback Count:** {usage.calls_fallback} (reasons: {fallback_detail})
- **Total Tokens:** {usage.total_tokens} (input: {usage.input_tokens}, output: {usage.output_tokens})
- **Average Tokens per Request:** {avg_tokens:.2f}
- **Estimated Total Cost:** {cost_label}

## Notes

- All numerical metrics, `as_of` cutoff filtering, eligibility checks, spend caps, and budget allocations are computed deterministically in Python (`evidence_resolver.py`, `metric_calculator.py`, `decision_engine.py`, `validator.py`).
- OpenAI calls use the official `openai` Python SDK with Pydantic structured outputs (`chat.completions.parse`) and ID/number grounding checks; API keys are read solely from `.env` / environment variables and are never logged.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def main() -> int:
    repo_root = CODE_DIR.parent
    parser = argparse.ArgumentParser(description="Run LangGraph + OpenAI marketing decision agent.")
    parser.add_argument("--dataset-dir", type=Path, default=repo_root / "dataset")
    parser.add_argument("--requests-file", default="marketing_requests.csv")
    parser.add_argument("--output", type=Path, default=repo_root / "output.csv")
    parser.add_argument(
        "--traces",
        type=Path,
        default=CODE_DIR / "evaluation" / "scored_traces.jsonl",
    )
    parser.add_argument(
        "--usage-report",
        type=Path,
        default=CODE_DIR / "evaluation" / "usage_report.md",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run against sample_marketing_requests.csv into /tmp/sample_pred.csv for validation.",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable OpenAI calls and run purely via deterministic LangGraph fallback path.",
    )
    args = parser.parse_args()

    if args.sample:
        return run_pipeline(
            dataset_dir=args.dataset_dir,
            requests_file="sample_marketing_requests.csv",
            output_csv=Path("/tmp/sample_pred.csv"),
            traces_jsonl=Path("/tmp/sample_traces.jsonl"),
            usage_report_md=None,
            enable_llm=not args.no_llm,
        )

    return run_pipeline(
        dataset_dir=args.dataset_dir,
        requests_file=args.requests_file,
        output_csv=args.output,
        traces_jsonl=args.traces,
        usage_report_md=args.usage_report,
        enable_llm=not args.no_llm,
    )


if __name__ == "__main__":
    raise SystemExit(main())
