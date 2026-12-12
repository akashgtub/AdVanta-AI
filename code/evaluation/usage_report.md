# Token Usage and Cost Report

## Execution Summary

- **Run Target:** `/home/akash/Projects/hackerrank-orchestrate-december26/output.csv`
- **Requests Processed:** 500
- **Execution Mode:** LangGraph workflow (`request_understanding` -> `evidence_retrieval` -> `performance_analysis` -> `decision` -> `creative_analysis` -> `experiment_analysis` -> `validation` with conditional `fallback`)
- **Total Runtime:** 2.67 seconds (LLM API latency: 0.00s)
- **API Budget Guard:** Hard application limit `$2.00` (preserving `$40.00` reserve); estimated spend `$0.0000`, remaining `$2.0000`

## Decision Path Breakdown

| Decision Path | Request Count | Meaning |
| --- | ---: | --- |
| OpenAI-Assisted (`openai_assisted`) | 0 | OpenAI extracted/verified request understanding or creative explanation backed by deterministic Python calculations |
| Deterministic Fallback (`deterministic_fallback`) | 0 | Handled smoothly via `fallback_node` on API timeout/error, budget guard, or invalid/ungrounded output |
| Deterministic Fast Path / Only (`deterministic_only`) | 500 | Processed directly by deterministic engine (`--no-llm` or selective routing when AI adds no value) |

## Model Breakdown

| Provider | Model Name | Calls Attempted | Calls Succeeded | Cache Hits | Selective Skips | Fallbacks | Input Tokens | Output Tokens | Total Tokens | Avg Tokens / Request | Estimated Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| OpenAI | `gpt-6.2-sol` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | $0.0000 (ceiling: $2.00; protected reserve: $40.00) |

## Totals

- **Total Model Calls Attempted:** 0 (request understanding: 0, creative explanation: 0)
- **Total Model Calls Succeeded:** 0
- **Cache Hits (identical requests/creatives reused):** 0
- **Selective Skips (deterministic fast path):** 0
- **Fallback Count:** 0 (reasons: none)
- **Total Tokens:** 0 (input: 0, output: 0)
- **Average Tokens per Request:** 0.00
- **Estimated Total Cost:** $0.0000 (ceiling: $2.00; protected reserve: $40.00)

## Notes

- All numerical metrics, `as_of` cutoff filtering, eligibility checks, spend caps, and budget allocations are computed deterministically in Python (`evidence_resolver.py`, `metric_calculator.py`, `decision_engine.py`, `validator.py`).
- OpenAI calls use the official `openai` Python SDK with Pydantic structured outputs (`chat.completions.parse`) and ID/number grounding checks; API keys are read solely from `.env` / environment variables and are never logged.
