# Token Usage and Cost Report

## Execution Summary

- **Run Target:** `/tmp/sample_det.csv`
- **Requests Processed:** 37
- **Execution Mode:** LangGraph workflow (`request_understanding` -> `evidence_retrieval` -> `performance_analysis` -> `decision` -> `creative_analysis` -> `experiment_analysis` -> `validation` with conditional `fallback`)
- **Total Runtime:** 1.75 seconds (LLM API latency: 0.00s)

## Decision Path Breakdown

| Decision Path | Request Count | Meaning |
| --- | ---: | --- |
| OpenAI-Assisted (`openai_assisted`) | 0 | OpenAI extracted/verified request understanding (or creative explanation) backed by deterministic Python calculations |
| Deterministic Fallback (`deterministic_fallback`) | 0 | OpenAI unavailable or model output rejected by Pydantic/grounding validation; handled by `fallback_node` |
| Deterministic Only (`deterministic_only`) | 37 | Run executed with LLM disabled (`--no-llm` / `ORCHESTRATE_ENABLE_LLM=0`) |

## Model Breakdown

| Provider | Model Name | Calls Attempted | Calls Succeeded | Cache Hits | Fallbacks | Input Tokens | Output Tokens | Total Tokens | Avg Tokens / Request | Estimated Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| OpenAI | `gpt-6.2-sol` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | $0.00 |

## Totals

- **Total Model Calls Attempted:** 0 (request understanding: 0, creative explanation: 0)
- **Total Model Calls Succeeded:** 0
- **Cache Hits (identical requests/creatives reused):** 0
- **Fallback Count:** 0 (reasons: none)
- **Total Tokens:** 0 (input: 0, output: 0)
- **Average Tokens per Request:** 0.00
- **Estimated Total Cost:** $0.00

## Notes

- All numerical metrics, `as_of` cutoff filtering, eligibility checks, spend caps, and budget allocations are computed deterministically in Python (`evidence_resolver.py`, `metric_calculator.py`, `decision_engine.py`, `validator.py`).
- OpenAI calls use the official `openai` Python SDK with Pydantic structured outputs (`chat.completions.parse`) and ID/number grounding checks; API keys are read solely from `.env` / environment variables and are never logged.
