# Marketing Campaign Decision Agent & Evaluator

Deterministic, evidence-driven Python solution for the HackerRank Orchestrate December 2026 challenge (*Are the Campaigns Working?*).

## Setup Instructions

Requirements:
- Python 3.10+ (tested on Python 3.14.10)
- Pillow (`PIL`) for local image dimension/luminance verification
- `ffprobe` (optional, from FFmpeg) for local video duration verification
- No external LLM API keys required

Install optional/declared Python dependency if needed in a fresh environment:

```bash
pip install -r requirements.txt
```

## Reproduce `output.csv` and Evaluation Reports

From the repository root (with `dataset/` intact):

```bash
python3 code/main.py
python3 code/evaluation/main.py
```

- `python3 code/main.py` generates:
  - `output.csv` at the repository root (all 500 scored requests)
  - `code/evaluation/scored_traces.jsonl` (per-case retrieval & decision traces)
  - `code/evaluation/usage_report.md` (honest token/cost report; 0 external LLM calls)
- `python3 code/evaluation/main.py` independently recomputes metrics from `dataset/*.sqlite` and writes `code/evaluation/evaluation.md` with one verdict per scored `case_id`.

To validate against the 37 worked sample requests first:

```bash
python3 code/main.py --sample
```

## Architecture

- `main.py` — CLI entry point, CSV serializer, trace logger, and usage report writer
- `models.py` — Typed dataclasses for requests, briefs, scopes, limits, deliveries, and performance
- `context_loader.py` — Loads all 30 campaign briefs (`dataset/campaign_briefs/*.md`), requests CSV, and read-only SQLite connections
- `evidence_resolver.py` — Enforces `reported_on <= as_of` and `delivery_date <= as_of` cutoffs and resolves latest snapshots per `(delivery_id, event)`, `(delivery_id, metric)`, and `(scope_id, ad_id)`
- `metric_calculator.py` — Aggregates multi-delivery `(ad_id, scope_id)` performance, computes `cost_per_outcome`, `max_confirmed_outcomes`, and `net_value` (including signed per-unit contributions, `incentive_cost_usd`, and indivisible full-budget block projections), checks secondary metric constraints, and preserves `null` for `pending`/`unavailable` states
- `creative_catalog.py` — Handles newline-separated carousel `media_path`s, inspects local media assets via Pillow/`ffprobe`, enforces placement approval & verified signed trafficking handoff rules, and ranks `video_segment_metrics` by CTA clicks per 100 playbacks
- `experiment_analyst.py` — Analyzes completed `ab_tests` (available by `as_of`) across arms and designs proposed A/B tests with `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` feasibility checks
- `decision_engine.py` — Optimizes constrained budget allocation under scope eligibility, scope spend caps, ad limits, and secondary limits; reconciles `unallocated_budget_usd`; builds traceable `evidence_refs_json` and rationales
- `validator.py` — Validates schema, compact single-line JSON, budget reconciliation, and constraint compliance
- `evaluation/main.py` — Independent 500-case evaluator producing `evaluation/evaluation.md`

## How Comparisons Are Used

1. **Completed A/B Tests (`ab_tests.sqlite`):** For any comparison touching case deliveries with `reported_on <= as_of`, deliveries are aggregated per arm (`spend_usd`, `qualifying_outcomes`, primary metric, secondary metric pass/fail), and catalog/playback-window differences are checked to distinguish isolated creative edits from multi-variable changes.
2. **Proposed A/B Tests:** When a request asks for a follow-up test or copy/opening experiment, the agent constructs a controlled `proposed` comparison holding audience, placement, offer, and spend per arm fixed, specifying a decision rule tied to the primary objective and secondary limit, and computing `estimated_cost_usd`, `fits_budget`, and `fits_deadline` whenever test prices or result deadlines are provided.

## How the Evaluator Reviews Decisions

`evaluation/main.py` independently re-queries `dataset/` for all 500 scored `case_id`s and verifies:
- **Evidence:** Campaign brief retrieval, scope ownership, and strict `<= as_of` cutoff compliance for every cited record.
- **Reasoning:** Exact agreement of `decision_metrics_json` (values, statuses, `meets_limit`), media asset existence, and proposed test budget math.
- **Decision:** Exact CSV/JSON contract compliance, budget reconciliation, scope eligibility, scope/ad spend caps, creative eligibility, and secondary limit adherence.

## Reproducibility & Nondeterminism

The entire solution is **100% deterministic**: there are no stochastic LLM calls, random seeds, or network dependencies, so repeated runs on identical inputs reproduce `output.csv` byte-for-byte.
