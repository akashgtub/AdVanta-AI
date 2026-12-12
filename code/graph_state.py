"""Shared Pydantic state definition for the LangGraph marketing decision agent."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from models import (
    CampaignBrief,
    DeliveryRecord,
    MarketingRequest,
    ScopeRecord,
    VariantScopePerformance,
)
from openai_client import CreativeExplanation, RequestUnderstanding


class AgentState(BaseModel):
    """Shared state passed across all LangGraph workflow nodes."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Inputs
    request: MarketingRequest
    brief: Optional[CampaignBrief] = None

    # OpenAI request understanding & status
    request_understanding: Optional[RequestUnderstanding] = None
    llm_status: str = "pending"  # openai_ok | openai_cached | fallback_unavailable | fallback_invalid | deterministic_only
    decision_mode: str = "deterministic_only"  # openai_assisted | deterministic_fallback | deterministic_only

    # Evidence retrieval
    scopes: list[ScopeRecord] = Field(default_factory=list)
    deliveries: list[DeliveryRecord] = Field(default_factory=list)
    media_inspections: dict[str, dict[str, Any]] = Field(default_factory=dict)
    ref_deliv_info: Optional[dict[str, Any]] = None

    # Performance & allocation
    perfs: list[VariantScopePerformance] = Field(default_factory=list)
    allocations: list[dict[str, Any]] = Field(default_factory=list)
    unallocated_budget_usd: float = 0.0
    alloc_notes: list[str] = Field(default_factory=list)

    # Creative & experiment analysis
    creative_recommendations: list[dict[str, Any]] = Field(default_factory=list)
    creative_refs: list[dict[str, str]] = Field(default_factory=list)
    creative_explanation: Optional[CreativeExplanation] = None
    analyzed_comparisons: list[dict[str, Any]] = Field(default_factory=list)
    ab_refs: list[dict[str, str]] = Field(default_factory=list)
    proposed_comparison: Optional[dict[str, Any]] = None
    prop_refs: list[dict[str, str]] = Field(default_factory=list)

    # Final assembled outputs & validation
    evidence_refs: list[dict[str, str]] = Field(default_factory=list)
    base_rationale: str = ""
    final_rationale: str = ""
    output_row: dict[str, Any] = Field(default_factory=dict)
    validation_errors: list[str] = Field(default_factory=list)
    fallback_applied: bool = False

    # Trace & token accounting
    node_history: list[str] = Field(default_factory=list)
    token_usage: dict[str, int] = Field(default_factory=dict)
