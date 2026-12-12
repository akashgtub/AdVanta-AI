"""Centralized configuration for OpenAI + LangGraph integration and API budget protection."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env", override=False)

TOTAL_API_BUDGET_USD = 100.0
PROTECTED_RESERVE_USD = 40.0
MAX_ALLOWED_APP_BUDGET_USD = 2.0  # $2.00 cumulative maximum spending cap
DEFAULT_MODEL_NAME = "gpt-4o-mini"  # Documented non-secret fallback matching .env.example


def _resolved_hard_budget() -> float:
    raw = os.environ.get("OPENAI_HARD_BUDGET_USD", str(MAX_ALLOWED_APP_BUDGET_USD))
    try:
        val = float(raw)
    except ValueError:
        val = MAX_ALLOWED_APP_BUDGET_USD
    # Never allow exceeding the $2.00 cumulative cap
    return max(0.0, min(val, MAX_ALLOWED_APP_BUDGET_USD))


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for OpenAI API inference with strict $2.00 hard spending cap."""

    provider: str = "OpenAI"
    model_name: str = os.environ.get("OPENAI_MODEL", "").strip() or DEFAULT_MODEL_NAME
    timeout_seconds: float = 20.0
    max_retries: int = 2
    max_completion_tokens: int = 240
    enable_cache: bool = True
    enable_llm: bool = os.environ.get("ORCHESTRATE_ENABLE_LLM", "1") != "0"
    selective_llm: bool = os.environ.get("ORCHESTRATE_SELECTIVE_LLM", "1") != "0"
    enable_rationale_refinement: bool = os.environ.get("ORCHESTRATE_OPENAI_RATIONALE", "1") != "0"
    total_api_budget_usd: float = TOTAL_API_BUDGET_USD
    protected_reserve_usd: float = PROTECTED_RESERVE_USD
    hard_budget_usd: float = _resolved_hard_budget()
    # Conservative per-1M token cost estimates for pre-call budget protection (override via env if known)
    input_cost_per_1m_usd: float = float(os.environ.get("OPENAI_INPUT_COST_PER_1M", "5.0"))
    output_cost_per_1m_usd: float = float(os.environ.get("OPENAI_OUTPUT_COST_PER_1M", "15.0"))


def get_openai_api_key() -> str:
    """Read OPENAI_API_KEY from process environment (populated from .env at import if present)."""
    return os.environ.get("OPENAI_API_KEY", "").strip()


DEFAULT_MODEL_CONFIG = ModelConfig()
