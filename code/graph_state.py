"""Shared Pydantic state definition for the LangGraph marketing decision agent."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from models import (
    AdLimitRecord,
    CampaignBrief,
    DeliveryRecord,
    MarketingRequest,
    OutcomeReportRecord,
    ScopeRecord,
    SecondaryReportRecord,
    VariantScopePerformance,
    VideoSegmentRecord,
)
from openai_client import CreativeExplanation, GroundedReasoningReport, RequestUnderstanding
from policies import RequestPolicyProfile


class AgentState(BaseModel):
    """Shared state passed across all LangGraph workflow nodes."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Inputs & declarative policy
    request: MarketingRequest
    brief: Optional[CampaignBrief] = None
    policy_profile: Optional[RequestPolicyProfile] = None

    # LLM request understanding & status
    request_understanding: Optional[RequestUnderstanding] = None
    llm_status: str = "pending"  # openai_ok | openai_cached | fallback_unavailable | fallback_invalid | fallback_budget_limit | deterministic_only | deterministic_fast_path
    decision_mode: str = "deterministic_only"  # openai_assisted | deterministic_fallback | deterministic_only

    # Evidence retrieval (preloaded once per case to avoid duplicate SQLite queries)
    scopes: list[ScopeRecord] = Field(default_factory=list)
    deliveries: list[DeliveryRecord] = Field(default_factory=list)
    resolved_ad_limits: dict[tuple[str, str], AdLimitRecord] = Field(default_factory=dict)
    resolved_outcomes: dict[tuple[str, str], OutcomeReportRecord] = Field(default_factory=dict)
    resolved_secondary: dict[tuple[str, str], SecondaryReportRecord] = Field(default_factory=dict)
    resolved_video_segments: dict[str, list[VideoSegmentRecord]] = Field(default_factory=dict)
    media_inspections: dict[str, dict[str, Any]] = Field(default_factory=dict)
    ref_deliv_info: Optional[dict[str, Any]] = None

    # Performance & allocation
    perfs: list[VariantScopePerformance] = Field(default_factory=list)
    allocations: list[dict[str, Any]] = Field(default_factory=list)
    unallocated_budget_usd: float = 0.0
    alloc_notes: list[str] = Field(default_factory=list)

    # Creative, experiment & grounded LLM reasoning
    creative_recommendations: list[dict[str, Any]] = Field(default_factory=list)
    creative_refs: list[dict[str, str]] = Field(default_factory=list)
    creative_explanation: Optional[CreativeExplanation] = None
    decision_intelligence: Optional[dict[str, Any]] = None
    strategic_summary: Optional[dict[str, Any]] = None
    grounded_reasoning: Optional[GroundedReasoningReport] = None
    acceptance_status: Optional[str] = None
    validation_diagnostics: list[dict[str, Any]] = Field(default_factory=list)
    evidence_packet: str = ""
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
    recovery_attempted: bool = False  # Tracks post-validation recovery independently of fast-path routing

    # Trace, latency & token accounting
    node_history: list[str] = Field(default_factory=list)
    node_timings_ms: dict[str, float] = Field(default_factory=dict)
    token_usage: dict[str, int] = Field(default_factory=dict)
