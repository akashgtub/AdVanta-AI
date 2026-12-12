"""Centralized configuration for Qwen3 + Ollama + LangGraph integration."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for local Ollama Qwen3 0.6B inference."""

    provider: str = "Ollama"
    model_name: str = os.environ.get("ORCHESTRATE_QWEN_MODEL", "qwen3:0.6b")
    base_url: str = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    temperature: float = 0.0
    timeout_seconds: float = 15.0
    num_predict: int = 256
    disable_thinking: bool = True
    enable_cache: bool = True
    enable_llm: bool = os.environ.get("ORCHESTRATE_ENABLE_LLM", "1") != "0"
    enable_rationale_refinement: bool = os.environ.get("ORCHESTRATE_QWEN_RATIONALE", "1") != "0"


DEFAULT_MODEL_CONFIG = ModelConfig()
