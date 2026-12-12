# Marketing Campaign Decision Agent & Evaluator (LangGraph + OpenAI + Deterministic Core)

Hybrid LangGraph marketing decision agent combining **OpenAI API** (via the official `openai` Python SDK) for structured request understanding and grounded creative explanation with a **deterministic Python SQLite + optimization core** for exact metrics, cutoffs, limits, allocations, and validation.

## Setup Instructions

Requirements:
- Python 3.10+ (tested on Python 3.14.10)
- `.env` at repository root containing `OPENAI_API_KEY` and `OPENAI_MODEL` (see `.env.example`; never commit `.env`)
- `ffprobe` (optional, from FFmpeg) for local video duration verification

Install dependencies:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r code/requirements.txt
```

## Reproduce `output.csv`, Tests, and Evaluation Reports

From the repository root (with `dataset/` intact):

```bash
# Run full 500-case LangGraph + OpenAI pipeline
.venv/bin/python code/main.py

# Or force pure deterministic baseline (without OpenAI API calls)
.venv/bin/python code/main.py --no-llm

# Run 37-sample validation
.venv/bin/python code/main.py --sample

# Run independent 500-case evaluator
.venv/bin/python code/evaluation/main.py

# Run unit & integration test suite
.venv/bin/python -m pytest code/tests -v
```

## Architecture

- `config.py` — Loads `.env` via `python-dotenv` and centralizes `ModelConfig` (`OPENAI_MODEL`, timeouts, retries, caching) without logging credentials
- `openai_client.py` — Reusable `OpenAI` SDK wrapper with Pydantic structured outputs (`RequestUnderstanding`, `CreativeExplanation`), strict grounding/objective validation, response caching, retry/error handling, and token usage tracking
- `graph_state.py` — Shared Pydantic `AgentState` across all LangGraph nodes
- `langgraph_agent.py` — Compiled 8-node `StateGraph`:
  - `request_understanding` -> conditional (`fallback` if unavailable/invalid, else `evidence_retrieval`)
  - `evidence_retrieval` -> `performance_analysis` -> `decision` -> `creative_analysis` -> `experiment_analysis` -> `validation` -> conditional (`fallback` on validation error, else `END`)
- `context_loader.py`, `evidence_resolver.py`, `metric_calculator.py`, `creative_catalog.py`, `experiment_analyst.py`, `decision_engine.py`, `validator.py` — Deterministic Python source of truth for SQLite queries, `as_of` cutoffs, metric math, constraints, media checks, A/B comparisons, and schema validation
- `evaluation/main.py` — Independent 500-case evaluator generating `evaluation/evaluation.md`

## Reproducibility & Nondeterminism

- All financial allocations, metric calculations, cutoffs, eligibility checks, and `evidence_refs_json` are **100% deterministic** in Python.
- OpenAI structured outputs are validated by Pydantic and ID/number grounding checks; invalid, ungrounded, or failed API responses automatically route to `fallback_node`.
