# System Architecture — HackerRank Orchestrate December 2026

## Design Philosophy

The agent pairs **deterministic Python data engineering and constrained optimization** (as the non-negotiable source of truth) with **selective OpenAI structured-output reasoning orchestrated by LangGraph**:

- **Zero hallucinated metrics or evidence:** OpenAI never queries databases, calculates KPIs, invents evidence IDs, or selects budget allocations. All `as_of` filtering, snapshot tie-breaking, outcome attribution, secondary-rate arithmetic, spend caps, and CSV/JSON validation execute purely in deterministic Python.
- **Selective LLM routing + Budget Protection:** Straightforward requests execute on the deterministic fast path (`needs_llm_understanding`). Live OpenAI calls enforce a hard `$2.00` cumulative application ceiling (`MAX_ALLOWED_APP_BUDGET_USD = 2.0` in `config.py`), preserving a `$40.00` emergency reserve out of the `$100.00` API budget.
- **Automatic Recovery:** API errors (`RateLimitError`, `APITimeoutError`, `AuthenticationError`, `BadRequestError`), malformed responses, ungrounded text/IDs, or budget cap attainment route cleanly to `fallback_node` without halting batch execution.

---

## LangGraph Execution Flow

```mermaid
flowchart TD
    START(["MarketingRequest Row"]) --> RU["request_understanding_node"]
    RU -->|"openai_ok / openai_cached / fast_path"| ER["evidence_retrieval_node"]
    RU -->|"error / invalid / budget_limit / disabled"| FB["fallback_node"]
    FB --> ER
    ER -->|"SQLite <= as_of + brief"| PA["performance_analysis_node"]
    PA -->|"metrics + media inspection"| DEC["decision_node"]
    DEC -->|"allocations + unallocated budget"| CA["creative_analysis_node"]
    CA -->|"grounded recs + optional OpenAI explanation"| EA["experiment_analysis_node"]
    EA -->|"analyzed A/B + proposed test feasibility"| VAL["validation_node"]
    VAL -->|"0 errors"| END(["Serialized output.csv Row + Trace JSONL"])
    VAL -->|"validation_errors and not fallback_applied"| FB
```

---

## Module Responsibilities

| Component | File | Core Responsibility |
| --- | --- | --- |
| Config & Budget Guard | `config.py` | Loads `.env` via `python-dotenv`, exposes `ModelConfig`, enforces `hard_budget_usd <= 2.0` |
| OpenAI Wrapper | `openai_client.py` | Official `OpenAI` SDK (`chat.completions.parse`), Pydantic schemas (`RequestUnderstanding`, `CreativeExplanation`), ID/number grounding checks, exact caching, retry/timeout handling, pre-call spend guard |
| Graph State | `graph_state.py` | Pydantic-backed `AgentState` tracking request, intermediate tables, outputs, mode, fallback flag, and `node_history` |
| Orchestrator | `langgraph_agent.py` | Compiles and runs the 8-node LangGraph `StateGraph` (`build_marketing_graph`, `run_langgraph_case`) |
| Dataset Loader | `context_loader.py` | Loads 30 campaign briefs (`dataset/briefs/`), parses CSV requests, opens read-only SQLite connections across 8 databases |
| Evidence Resolver | `evidence_resolver.py` | Enforces strict `reported_on <= as_of` and `delivery_date <= as_of`, selects latest pre-cutoff snapshots cleanly, prefers `effective_on <= as_of` for `ad_limits` |
| Metric Calculator | `metric_calculator.py` | Computes `cost_per_outcome`, `net_value`, `max_confirmed_outcomes`, secondary percentages (`numerator / denominator * 100`), pending vs unavailable vs confirmed-zero states |
| Creative Analyst | `creative_catalog.py` | Checks Pillow image dimensions/luminance and `ffprobe` `.mp4` duration (`@lru_cache`), evaluates signed trafficking handoff conditions |
| Experiment Analyst | `experiment_analyst.py` | Reconciles completed `ab_tests`, removes contradictions between `varied` and `held_fixed`, adds full-variant attribution caveats when `len(varied) > 1`, checks proposed test cost/deadline feasibility against `unallocated_budget_usd` |
| Decision Engine | `decision_engine.py` | Ranks qualifying variants by client objective, respects scope & ad spend caps and indivisible blocks, builds grounded `null`-variant creative briefs and retention clearances, reconciles budget (`sum + unallocated == budget_usd`), emits traceable evidence refs & diagnostic rationale |
| Validator | `validator.py` | Validates 8 CSV columns, LF line endings, single-line compact JSON arrays, metric status consistency, budget reconciliation, and non-empty citations |
| Independent Evaluator | `evaluation/main.py` | Directly queries raw SQLite tables (without calling `metric_calculator` or `evidence_resolver`) to audit Evidence (`as_of`), Reasoning (metric math, A/B arm sums, `varied`/`held_fixed`, creative `source_id`, media assets), and Decision constraints |

---

## SQLite Evidence Topology

`DatasetContext` connects read-only to all 8 challenge databases under `dataset/`:

1. `case_scopes.sqlite` (`case_scopes`) — maps each `case_id` to eligible/ineligible scopes (`eligible`, `max_spend_usd`)
2. `ads.sqlite` (`ads`) — ad creative metadata (`ad_copy`, `cta`, newline-separated `media_path`, `ad_source`, `brand`)
3. `ad_limits.sqlite` (`ad_limits`) — timestamped spend caps and signed placement restrictions (`effective_on`, `reported_on`, `reason`)
4. `delivery_report.sqlite` (`delivery_report`) — pre-cutoff spend, impressions, clicks, interactions, video starts
5. `outcome_reports.sqlite` (`outcome_reports`) — timestamped funnel/outcome snapshots (`stage`, `event`, `count`, `measurement_definition`)
6. `secondary_reports.sqlite` (`secondary_reports`) — timestamped rate numerators/denominators (`numerator`, `denominator`, `settles_on`)
7. `ab_tests.sqlite` (`ab_tests`) — completed experiment arms (`arm_id`, `changed_element`, `held_fixed`, `reported_on`)
8. `video_segment_metrics.sqlite` (`video_segment_metrics`) — per-segment playback and CTA click performance

---

## Measured Performance Profile (500 Scored Cases)

Measured via `cProfile` on the deterministic LangGraph run (`--no-llm`, 500 cases in `4.53s`–`4.67s` with profiler overhead; `3.65s` wall-clock unprofiled = `7.3 ms/case`):

- **LangGraph Pregel execution (`run_langgraph_case`):** `~2.84s` across 9,000 graph stream ticks
- **Media asset inspection (`inspect_media_file`):** `1.48s` (`62` cold cache misses including `24` `.mp4` `ffprobe` subprocess probes; repeated references served from `@lru_cache`)
- **All SQLite queries (`evidence_resolver.py`):** `0.33s` total (`<0.7 ms/case`), confirming SQLite retrieval is not a bottleneck and requires no extra invalidation layer
- **Metric calculation & optimization (`metric_calculator.py` + `validator.py`):** `~0.32s` total

---

## Known Limitations

- **Multimodal vision API inference:** Creative visual checks currently combine deterministic asset verification (Pillow image dimensions & mean luminance, `ffprobe` `.mp4` duration, and `ad_limits` trafficking clearances) with copy/metadata reasoning rather than sending raw video frames to a paid multimodal model.
- **Mocked vs live API tests:** Unit tests validate API timeouts, rate limits, malformed schemas, caching, and `$2.00` cap exhaustion offline using mocked `OpenAI` transports so regression testing consumes zero API budget.
