"""Centralized configuration for LLM providers, pricing, and API budget protection."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env", override=False)

TOTAL_API_BUDGET_USD = 100.0
PROTECTED_RESERVE_USD = 40.0
PRIOR_SPENT_USD = 0.8970  # Observed prior 500-case baseline spend
MAX_ALLOWED_APP_BUDGET_USD = 2.0  # Default $2.00 cap for offline/baseline safety
MAX_AUTHORIZED_CUMULATIVE_USD = 7.0  # $2.00 baseline + $5.00 additional live test authorization
DEFAULT_MODEL_NAME = "gpt-4o-mini"  # Documented non-secret fallback matching .env.example

MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-6.2-sol": (2.00, 10.00),
}


def _resolved_hard_budget() -> float:
    raw = os.environ.get("OPENAI_HARD_BUDGET_USD", str(MAX_ALLOWED_APP_BUDGET_USD))
    try:
        val = float(raw)
    except ValueError:
        val = MAX_ALLOWED_APP_BUDGET_USD
    return max(0.0, min(val, MAX_AUTHORIZED_CUMULATIVE_USD))


def _model_pricing(model_name: str) -> tuple[float, float]:
    inp_override = os.environ.get("OPENAI_INPUT_COST_PER_1M")
    out_override = os.environ.get("OPENAI_OUTPUT_COST_PER_1M")
    default_in, default_out = MODEL_PRICING_PER_1M.get(model_name, (5.0, 15.0))
    return (
        float(inp_override) if inp_override else default_in,
        float(out_override) if out_override else default_out,
    )


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for structured LLM inference with strict cumulative spend guard."""

    provider: str = "OpenAI"
    model_name: str = os.environ.get("OPENAI_MODEL", "").strip() or DEFAULT_MODEL_NAME
    prompt_version: str = "v2.0-grounded"
    timeout_seconds: float = 20.0
    max_retries: int = 2
    max_completion_tokens: int = 1000
    enable_cache: bool = True
    enable_llm: bool = os.environ.get("ORCHESTRATE_ENABLE_LLM", "1") != "0"
    selective_llm: bool = os.environ.get("ORCHESTRATE_SELECTIVE_LLM", "1") != "0"
    enable_rationale_refinement: bool = os.environ.get("ORCHESTRATE_OPENAI_RATIONALE", "1") != "0"
    total_api_budget_usd: float = TOTAL_API_BUDGET_USD
    protected_reserve_usd: float = PROTECTED_RESERVE_USD
    hard_budget_usd: float = _resolved_hard_budget()
    input_cost_per_1m_usd: float = field(default=0.0)
    output_cost_per_1m_usd: float = field(default=0.0)

    def __post_init__(self) -> None:
        if self.input_cost_per_1m_usd == 0.0 and self.output_cost_per_1m_usd == 0.0:
            inp, out = _model_pricing(self.model_name)
            object.__setattr__(self, "input_cost_per_1m_usd", inp)
            object.__setattr__(self, "output_cost_per_1m_usd", out)


def get_openai_api_key() -> str:
    """Read OPENAI_API_KEY from process environment (populated from .env at import if present)."""
    return os.environ.get("OPENAI_API_KEY", "").strip()


DEFAULT_MODEL_CONFIG = ModelConfig()
