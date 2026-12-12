# Marketing Campaign Decision Agent & Evaluator (LangGraph + OpenAI + Deterministic Core)

Production-ready LangGraph marketing decision agent combining **OpenAI API** (via the official `openai` Python SDK) for selective natural-language intent extraction and grounded creative explanation with a **deterministic Python SQLite + optimization core** for exact metrics, cutoffs, spend limits, budget allocations, and output validation.

## Capabilities & Execution Modes

- **OpenAI-Assisted (`openai_assisted`):** Invokes OpenAI with strict Pydantic structured outputs (`RequestUnderstanding`, `CreativeExplanation`), ID/number grounding verification, exact request/creative response caching, and selective routing (`ORCHESTRATE_SELECTIVE_LLM=1`) so API calls run only where natural-language or creative interpretation adds value.
- **Deterministic Fast Path & Fallback (`deterministic_only`, `deterministic_fallback`):** Enforces a hard **$2.00 cumulative spending cap** (preserving a **$40.00 emergency reserve** out of a $100.00 API budget) and automatically recovers via `fallback_node` on missing credentials, API timeouts/errors, budget-cap attainment, or invalid/ungrounded outputs.
- **Deterministic Source of Truth:** All SQLite queries, historical `as_of` cutoffs, multi-snapshot resolution, attribution windows, metric math, eligibility, spend caps, and budget reconciliation run deterministically in Python.

## Setup Instructions

Requirements:
- Python 3.10+ (verified on Python 3.14.10)
- `.env` at repository root containing `OPENAI_API_KEY`, `OPENAI_MODEL`, and optional `OPENAI_HARD_BUDGET_USD=2.0` (see `.env.example`; excluded from Git via `.gitignore`)
- `ffprobe` (optional, from FFmpeg) for local video stream duration verification

Install dependencies:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r code/requirements.txt
```

## Commands to Run & Verify

From the repository root (with `dataset/` intact):

```bash
# 1. Run unit, integration, budget-guard, and fallback tests
.venv/bin/python -m pytest code/tests -v

# 2. Validate 37 sample cases with OpenAI + LangGraph
.venv/bin/python code/main.py --sample

# 3. Run full 500-case LangGraph + OpenAI pipeline (requires approval / live budget)
.venv/bin/python code/main.py

# 4. Run pure deterministic baseline (zero API spend)
.venv/bin/python code/main.py --no-llm

# 5. Run independent 500-case evaluator
.venv/bin/python code/evaluation/main.py
```

## Architecture

- `config.py` — Loads `.env` via `python-dotenv`, enforces `hard_budget_usd <= 2.0` ($40 emergency reserve protection), and centralizes `ModelConfig`
- `openai_client.py` — Reusable `OpenAI` SDK client (`chat.completions.parse`), Pydantic schemas, grounding checks, exact caching, selective routing, retry/error handling, and pre-call `$2.00` budget guard
- `graph_state.py` — Shared Pydantic `AgentState`
- `langgraph_agent.py` — Compiled 8-node `StateGraph` (`request_understanding`, `fallback`, `evidence_retrieval`, `performance_analysis`, `decision`, `creative_analysis`, `experiment_analysis`, `validation`)
- `context_loader.py`, `evidence_resolver.py`, `metric_calculator.py`, `creative_catalog.py`, `experiment_analyst.py`, `decision_engine.py`, `validator.py` — Deterministic Python core
- `evaluation/main.py` — Independent evaluator producing `evaluation/evaluation.md`
