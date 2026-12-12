"""Data models for the HackerRank Orchestrate December 2026 marketing agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class MarketingRequest:
    """Single row from marketing_requests.csv or sample_marketing_requests.csv."""

    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: Optional[float]
    incentive_cost_usd: Optional[float]
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float


@dataclass
class CampaignBrief:
    """Parsed campaign brief markdown file."""

    campaign_id: str
    title: str
    file_path: str
    about: str
    primary_metric_text: str
    qualifying_outcome_text: str
    total_budget_usd: Optional[float]
    testing_allowance_usd: Optional[float]
    decision_deadline_text: str
    raw_text: str


@dataclass
class ScopeRecord:
    """Row from case_scopes.sqlite."""

    scope_id: str
    case_id: Optional[str]
    country: str
    region: Optional[str]
    audience: str
    platform: str
    channel: str
    device: Optional[str]
    os: Optional[str]
    language: Optional[str]
    age_band: Optional[str]
    eligible: Optional[int]
    max_spend_usd: Optional[float]


@dataclass
class AdRecord:
    """Row from ads.sqlite."""

    ad_id: str
    campaign_id: str
    ad_copy: str
    cta: str
    media_paths: list[str]
    ad_source: str
    brand: str


@dataclass
class AdLimitRecord:
    """Resolved latest ad_limit snapshot <= as_of for (scope_id, ad_id)."""

    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: Optional[float]
    remaining_capacity: Optional[int]
    effective_on: str
    reported_on: str
    reason: str
    is_indivisible_block: bool = False
    signed_contribution_usd: Optional[float] = None


@dataclass
class DeliveryRecord:
    """Row from delivery_report.sqlite."""

    delivery_id: str
    scope_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: Optional[int]
    video_starts: Optional[int]
    spend_usd: float
    ad_id: str


@dataclass
class OutcomeReportRecord:
    """Resolved outcome_reports snapshot <= as_of."""

    report_id: str
    delivery_id: str
    event: str
    stage: str
    count: Optional[int]
    reported_on: str
    settles_on: Optional[str]
    measurement_definition: Optional[str]


@dataclass
class SecondaryReportRecord:
    """Resolved secondary_reports snapshot <= as_of."""

    report_id: str
    delivery_id: str
    metric: str
    numerator: Optional[int]
    denominator: Optional[int]
    window_days: int
    reported_on: str
    settles_on: Optional[str]


@dataclass
class VideoSegmentRecord:
    """Row from video_segment_metrics.sqlite <= as_of."""

    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: Optional[int]
    reported_on: str

    @property
    def cta_per_100_starts(self) -> Optional[float]:
        if self.cta_clicks is None or self.playbacks_at_start <= 0:
            return None
        return round((self.cta_clicks / self.playbacks_at_start) * 100.0, 2)


@dataclass
class ABTestArmDelivery:
    """Row from ab_tests.sqlite <= as_of."""

    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str


@dataclass
class VariantScopePerformance:
    """Aggregated performance of one (ad_id, scope_id) pair as of request cutoff."""

    ad_id: str
    scope: ScopeRecord
    ad: AdRecord
    deliveries: list[DeliveryRecord]
    spend_usd: float
    qualifying_outcomes: Optional[int]
    primary_name: str
    primary_value: Optional[float]
    primary_unit: str
    primary_status: str  # confirmed | pending | unavailable | partial_window | projected
    secondary_name: str
    secondary_value: Optional[float]
    secondary_numerator: Optional[int]
    secondary_denominator: Optional[int]
    secondary_status: str  # confirmed | pending | unavailable | partial_window | projected
    secondary_operator: str
    secondary_limit: float
    meets_limit: Optional[bool]
    secondary_settles_on: Optional[str]
    primary_settles_on: Optional[str]
    ad_limit: Optional[AdLimitRecord] = None
    creative_eligible: bool = True
    creative_disqualification_reason: Optional[str] = None
    effective_cap_usd: float = 0.0
    is_indivisible_block: bool = False
    projected_outcomes: Optional[int] = None
    projected_net_value_usd: Optional[float] = None
    outcome_report_ids: list[str] = field(default_factory=list)
    secondary_report_ids: list[str] = field(default_factory=list)
    funnel_reports: list[OutcomeReportRecord] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_decision_metric_dict(self, include_counts: bool = True) -> dict[str, Any]:
        """Serialize to decision_metrics_json object per output_json.md."""
        entry: dict[str, Any] = {
            "ad_variant_id": self.ad_id,
            "scope": {"scope_id": self.scope.scope_id},
        }
        if include_counts:
            entry["spend_usd"] = _clean_num(self.spend_usd)
            entry["qualifying_outcomes"] = self.qualifying_outcomes
        entry["primary"] = {
            "name": self.primary_name,
            "value": _clean_num(self.primary_value) if self.primary_value is not None else None,
            "unit": self.primary_unit,
            "status": self.primary_status,
        }
        sec_dict: dict[str, Any] = {
            "name": self.secondary_name,
            "value": _clean_num(self.secondary_value) if self.secondary_value is not None else None,
            "unit": "percent",
            "status": self.secondary_status,
            "operator": self.secondary_operator,
            "limit": _clean_num(self.secondary_limit),
            "meets_limit": self.meets_limit,
        }
        if self.secondary_numerator is not None and self.secondary_denominator is not None:
            sec_dict["numerator"] = self.secondary_numerator
            sec_dict["denominator"] = self.secondary_denominator
        entry["secondary"] = sec_dict
        return entry


def _clean_num(val: Optional[float]) -> Optional[int | float]:
    if val is None:
        return None
    if isinstance(val, int):
        return val
    if abs(val - round(val)) < 1e-9:
        return int(round(val))
    return round(val, 2)
