# Are the Campaigns Working? — AI Marketing Decision & Budget Allocation Agent

Submission for **HackerRank Orchestrate · December 2026** (`improve/first-prize-audit`).

## Problem Statement & Business Use Case

Performance marketing teams routinely face noisy dashboards across campaigns with incomplete attribution windows, unsettled secondary quality metrics (e.g., cancellation rate, uninstall rate, no-show rate), conflicting historical report revisions, strict `as_of` cutoff deadlines, regional/audience scope caps, ad-level trafficking restrictions, and confounded A/B experiments.

This agent automates end-to-end campaign investment review for each client request (`marketing_requests.csv`):
1. Enforces strict point-in-time (`reported_on <= as_of`) historical evidence filtering to eliminate data leakage.
2. Evaluates primary objectives (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`) and secondary safety thresholds from underlying numerators, denominators, and settlement windows without coercing `pending` or `unavailable` values to zero.
3. Optimizes constrained budget allocation across eligible scopes and creatives while keeping unsupported dollars unallocated (`sum(allocation_usd) + unallocated_budget_usd == budget_usd`).
4. Grounds creative briefs, signed placement retention rules, video segment timestamp tests, and completed/proposed A/B comparisons in traceable dataset records.

---

## Technology Stack

| Technology | Role in Architecture | Why Chosen |
| --- | --- | --- |
| **Python 3.14 + Standard Library (`sqlite3`, `csv`, `json`)** | Core engine, snapshot resolution, evaluator | Exact numeric reproducibility, direct read-only SQLite access, zero extra database infrastructure |
| **LangGraph (`StateGraph`)** | 8-node workflow orchestration with conditional routing | Clean separation between LLM reasoning nodes, deterministic computation nodes, and automatic `fallback` recovery |
| **Official `openai` Python SDK + `python-dotenv`** | Selective intent understanding & creative explanation | Native structured outputs (`chat.completions.parse`), retry/timeout handling, and secure `.env` credential loading |
| **Pydantic v2** | Shared graph state (`AgentState`) & structured LLM validation | Rejects invalid types/schemas before LLM outputs touch downstream state |
| **Pillow + `ffprobe`** | Local image/video asset inspection | Verifies creative files on disk, dimensions, luminance, and `.mp4` duration deterministically |
| **pytest** | Offline regression & edge-case verification | Validates temporal cutoffs, snapshot conflicts, zero budgets, cap math, and API fallbacks without live spend |

---

## Execution Workflow

1. **Load Request & Guardrails (`config.py`, `context_loader.py`):** Reads client objective, secondary operator/limit, budget, `as_of` cutoff, and `decision_deadline`; initializes OpenAI client with the `$2.00` cumulative application cap (`$40.00` protected reserve out of `$100.00`).
2. **Understand Intent (`request_understanding` -> `fallback`):** Straightforward requests take the deterministic fast path; complex/creative requests optionally invoke OpenAI structured parsing with exact request caching and deterministic fallback on error/timeout/budget limit.
3. **Retrieve Evidence (`evidence_retrieval`):** Fetches campaign brief, eligible/ineligible `case_scopes`, deliveries (`delivery_date <= as_of`), latest pre-cutoff snapshots for `outcome_reports`, `secondary_reports`, `ad_limits`, `ab_tests`, and `video_segment_metrics`.
4. **Analyze Metrics & Optimize (`performance_analysis` -> `decision`):** Recomputes primary/secondary metrics, enforces secondary constraints (`meets_limit == true`) and creative eligibility, respects scope/ad caps and indivisible blocks, and reconciles exact budget.
5. **Analyze Creative & Experiments (`creative_analysis` -> `experiment_analysis`):** Inspects local media assets, assigns `null` `ad_variant_id` for net-new creative briefs, surfaces signed placement retention clearances (`ad_limit`), removes `varied` vs `held_fixed` contradictions, adds multi-element A/B attribution caveats, and checks proposed test cost/deadline against `unallocated_budget_usd`.
6. **Validate & Audit (`validation` + `evaluation/main.py`):** Verifies schema rules and independently recomputes metrics/caps/A/B outcomes directly from raw SQLite tables.

For detailed diagrams and module mapping, see [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Input & Output Contract

- **Inputs (`dataset/`):** `marketing_requests.csv` (500 scored requests), `sample_marketing_requests.csv` (37 validation requests), `briefs/*.md` (30 campaign briefs), 8 `.sqlite` databases, and `media/` assets.
- **Output (`output.csv` at repository root):** Exact 8-column LF UTF-8 CSV:
  `case_id,allocations_json,unallocated_budget_usd,decision_metrics_json,creative_recommendations_json,comparisons_json,evidence_refs_json,rationale`

Example structure for a net-new creative brief recommendation (`case_275`):
```json
[
  {
    "ad_variant_id": null,
    "element": "visual scene and opening copy",
    "reference": "Ford Pro UK ad_77: 'Take the road less paved...'",
    "proposed_change": "Create a new client-compliant ad brief adapting Ford Pro UK's concrete offer/workflow clarity...",
    "reason": "Inspired by peer creative ad_77 (Ford Pro UK); no existing base variant fits the new brief...",
    "source_id": "ad_77"
  }
]
```

---

## Evaluation Methodology & Actual Results

`evaluation/main.py` acts as an **independent evaluator** querying the raw SQLite files directly (without calling `metric_calculator` or `evidence_resolver`) across three pillars per case:
1. **Evidence:** Brief present, cited `outcome-report_*`, `secondary-report_*`, `ad-limit_*`, `delivery_*`, `ab-test_*`, and `video-segment_*` records exist and satisfy `reported_on <= as_of`.
2. **Reasoning:** Recomputes delivery spend, confirmed outcomes, CPO/max-outcome primary values, secondary numerators/denominators/rates/operators, A/B arm outcome sums, `varied`/`held_fixed` non-contradiction, multi-variable attribution caveats, creative `source_id` existence, and proposed test budget feasibility.
3. **Decision:** Confirms budget reconciliation, scope eligibility, creative eligibility, and raw scope/ad spend caps.

### Observed 500-Case Benchmarks

| Benchmark Run | Evaluator Pass Rate | Runtime | API Calls / Tokens | Estimated Cost (Cap `$2.00`) | Notes |
| --- | --- | --- | --- | --- | --- |
| **OpenAI + LangGraph Run (pre-Phase-2 baseline, backed up)** | `427/500 PASS` under stricter Phase-4 oracle (0 allocation/metric fails; 73 pre-fix A/B `varied`/`held_fixed` warnings); `500/500 PASS` on original oracle | 1126.48s | 342 calls (`gpt-6.2-sol`), 110,567 tokens | `$0.8970` (`$1.1030` remaining under `$2.00` cap) | `337` `openai_assisted`, `146` `deterministic_only`, `17` `deterministic_fallback`, `147` cache hits |
| **Verified Final Submission Run (`--no-llm`, Phase 2–7 improvements)** | **`500/500 PASS`, `0 FAIL`** on independent raw-SQLite evaluator | `3.65s` (7.3 ms/case) | 0 live API calls | `$0.0000` (zero extra spend; cumulative spend preserved at `$0.8970 / $2.00`) | Fixed `case_275` `null` variant, 5 placement-retention recs, and all 73 A/B `varied`/`held_fixed` & attribution findings; 500/500 exact parity on allocations, unallocated budget, and decision metrics |

---

## API Cost Guardrails & Failure Recovery

- **Hard Spend Cap:** `OPENAI_HARD_BUDGET_USD` is clamped to `<= 2.00` USD in `config.py`, keeping `$40.00` reserved out of the `$100.00` project budget.
- **Exact Caching:** Identical request prompts and creative payloads hit `_understanding_cache` and `_creative_cache`, eliminating duplicate API calls.
- **Graceful Recovery:** Missing keys, `AuthenticationError` (latches client off for the batch), `RateLimitError`, `APITimeoutError`, `BadRequestError`, invalid Pydantic payloads, ungrounded numbers/IDs, or cap exhaustion automatically transition to `fallback_node` while preserving full deterministic correctness.

---

## Installation & Execution

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r code/requirements.txt
# Optional: copy .env.example to .env to supply OPENAI_API_KEY and override OPENAI_MODEL (defaults safely to gpt-4o-mini)
```

Run tests, generation, and independent evaluation from the repository root:

```bash
# Offline unit + edge-case + regression test suite (17 tests, zero API cost; pytest.ini excludes @pytest.mark.live)
.venv/bin/python -m pytest code/tests -v

# Optional live API connectivity check (requires OPENAI_API_KEY and network)
.venv/bin/python -m pytest code/tests -m live -v

# Validate 37 sample requests offline
.venv/bin/python code/main.py --sample --no-llm

# Generate all 500 scored requests deterministically (zero API cost)
.venv/bin/python code/main.py --no-llm

# Optional: run with selective OpenAI reasoning (respects $2.00 cumulative cap)
.venv/bin/python code/main.py

# Run independent raw-SQLite 500-case evaluator
.venv/bin/python code/evaluation/main.py
```

---

## Known Limitations & Future Improvements

- **Static Asset Vision:** Image/video checks verify dimensions, pixel luminance, duration, and trafficking metadata rather than inspecting pixels/frames via a paid multimodal VLM. Adding optional cached vision verification for ambiguous crops is a natural extension.
- **Multi-day `cProfile` Cold Cost:** Cold `.mp4` probing via `ffprobe` accounts for `~1.2s` on first batch pass before `@lru_cache` warms.
- **Future LLM Re-enrichment:** The backed-up OpenAI-assisted run demonstrated `$0.8970` total spend; re-running live OpenAI rationale enrichment over the Phase-2 deterministic outputs can be enabled cleanly whenever live budget spend is desired without altering any numerical decision.
