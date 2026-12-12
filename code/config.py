"""Centralized configuration for OpenAI + LangGraph integration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env", override=False)


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for OpenAI API inference (never stores raw API keys in serialized state)."""

    provider: str = "OpenAI"
    model_name: str = os.environ.get("OPENAI_MODEL", "")
    timeout_seconds: float = 20.0
    max_retries: int = 2
    max_completion_tokens: int = 180
    enable_cache: bool = True
    enable_llm: bool = os.environ.get("ORCHESTRATE_ENABLE_LLM", "1") != "0"
    enable_rationale_refinement: bool = os.environ.get("ORCHESTRATE_OPENAI_RATIONALE", "1") != "0"


def get_openai_api_key() -> str:
    """Read OPENAI_API_KEY from environment loaded via python-dotenv."""
    load_dotenv(REPO_ROOT / ".env", override=False)
    return os.environ.get("OPENAI_API_KEY", "").strip()


DEFAULT_MODEL_CONFIG = ModelConfig()
