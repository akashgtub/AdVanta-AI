"""CLI entry point for the HackerRank Orchestrate December 2026 marketing agent."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

# Ensure `code/` directory is on sys.path regardless of working directory
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from context_loader import DatasetContext
from decision_engine import solve_case
from validator import REQUIRED_COLUMNS, validate_case_row, validate_csv_file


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
) -> int:
    t0 = time.perf_counter()
    ctx = DatasetContext(dataset_dir)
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
                row, trace = solve_case(ctx, req)
                errs = validate_case_row(ctx, req, row)
                if errs:
                    validation_errors.extend([f"{req.case_id}: {e}" for e in errs])
                writer.writerow(serialize_row(row))
                f_tr.write(json.dumps(trace, ensure_ascii=False) + "\n")

        csv_errs = validate_csv_file(output_csv, requests)
        validation_errors.extend(csv_errs)
        elapsed = time.perf_counter() - t0

        if usage_report_md is not None:
            _write_usage_report(usage_report_md, len(requests), elapsed, output_csv)

        print(
            f"Processed {len(requests)} requests in {elapsed:.2f}s -> {output_csv} "
            f"(validation_errors={len(validation_errors)})"
        )
        if validation_errors:
            for e in validation_errors[:20]:
                print("  ERROR:", e)
            return 1
        return 0
    finally:
        ctx.close()


def _write_usage_report(path: Path, n_requests: int, elapsed_s: float, output_csv: Path) -> None:
    content = f"""# Token Usage and Cost Report

## Execution Summary

- **Run Target:** `{output_csv}`
- **Requests Processed:** {n_requests}
- **Execution Mode:** Deterministic Python SQLite + creative/experiment analysis pipeline (no external LLM API calls)
- **Runtime:** {elapsed_s:.2f} seconds

## Model Breakdown

| Provider | Model Name | Model Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens / Request | Estimated Cost (USD) | Avg Cost / Request (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| None (Deterministic Engine) | N/A | 0 | 0 | 0 | 0 | 0.00 | $0.00 | $0.00 |

## Totals

- **Total Model Calls:** 0
- **Total Tokens:** 0
- **Average Tokens per Request:** 0.00
- **Estimated Total Cost:** $0.00
- **Estimated Cost per Request:** $0.00

## Notes

- No external LLM provider API keys were configured in the runtime environment.
- Media inspection (still image dimensions/luminance via Pillow and video stream durations via `ffprobe`) and all metric, cutoff, limit, and A/B test computations ran locally without external API calls.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def main() -> int:
    repo_root = CODE_DIR.parent
    parser = argparse.ArgumentParser(description="Run marketing decision agent.")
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
    args = parser.parse_args()

    if args.sample:
        return run_pipeline(
            dataset_dir=args.dataset_dir,
            requests_file="sample_marketing_requests.csv",
            output_csv=Path("/tmp/sample_pred.csv"),
            traces_jsonl=Path("/tmp/sample_traces.jsonl"),
            usage_report_md=None,
        )

    return run_pipeline(
        dataset_dir=args.dataset_dir,
        requests_file=args.requests_file,
        output_csv=args.output,
        traces_jsonl=args.traces,
        usage_report_md=args.usage_report,
    )


if __name__ == "__main__":
    raise SystemExit(main())
