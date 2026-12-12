"""Declarative request policies, intent extraction, and generalized rule parsers."""

from __future__ import annotations

import math
import re
from datetime import date, timedelta
from typing import Any, Optional

from pydantic import BaseModel, Field

from models import AdLimitRecord, MarketingRequest, VariantScopePerformance


class RequestPolicyProfile(BaseModel):
    """Typed, reusable policy profile derived from a MarketingRequest."""

    wants_ab_proposal: bool = False
    wants_new_creative_brief: bool = False
    wants_peer_adaptation: bool = False
    wants_creative_retention: bool = False
    wants_video_timestamp: bool = False
    wants_trafficking_handoff: bool = False
    wants_placement_review: bool = False
    requires_llm_reasoning: bool = False
    intent_actions: list[str] = Field(default_factory=lambda: ["allocate_budget"])
    explicit_creative_requirements: list[str] = Field(default_factory=list)


_PROPOSED_TEST_TRIGGERS: tuple[str, ...] = (
    "propose",
    "design a",
    "design an",
    "a/b design",
    "sketch the",
    "sketch a",
    "recommend a ",
    "recommend an ",
    "follow-up a/b test",
    "follow-up test",
    "specify a follow-up",
    "future test",
    "next edit",
    "what a/b test",
    "assess a separate test",
    "testable sentence",
    "controlled test",
    "opening-shot test",
    "opening-copy test",
    "run a meaningful",
    "whether the balance can buy",
    "delivery-message test",
    "price the london video experiment",
    "price the test",
    "have a result by",
    "signed test inventory",
    "split test",
    "run an experiment",
    "experiment budget",
)

_RETENTION_TRIGGERS: tuple[str, ...] = (
    "carry over",
    "remain in the artwork",
    "need to retain",
    "what must be displayed",
    "storefront artwork",
)

_PLACEMENT_REVIEW_TRIGGERS: tuple[str, ...] = (
    "placement approval requires",
    "recommend a ",
    "propose a ",
    "design a ",
    "what a/b test",
    "sketch the ",
    "testable sentence",
    "specify a follow-up",
    "controlled test",
    "draft a controlled",
)

_VIDEO_TS_TRIGGERS: tuple[str, ...] = (
    "timestamp",
    "opening-shot",
    "opening shot",
    "opening edit",
    "video opening",
    "cta clicks per 100",
)

_NEW_BRIEF_TRIGGERS: tuple[str, ...] = (
    "needs a brief",
    "brief for one new",
    "new still-image",
    "new video ad",
    "creative refresh brief",
)

_LLM_REASONING_MARKERS: tuple[str, ...] = (
    "propose",
    "design",
    "sketch",
    "recommend a",
    "test",
    "experiment",
    "comparison",
    "a/b",
    "timestamp",
    "video",
    "image",
    "creative",
    "peer",
    "benchmark",
    "reference extract",
    "signed contribution",
    "decide what can go live",
    "placement approval requires",
    "needs a brief",
    "conflict",
    "uncertain",
    "trade-off",
)


def extract_request_policy(req: MarketingRequest) -> RequestPolicyProfile:
    """Parse a MarketingRequest into a typed, reusable RequestPolicyProfile."""
    q = req.question
    q_l = q.lower()

    wants_ab = any(t in q_l for t in _PROPOSED_TEST_TRIGGERS)
    wants_new_brief = any(t in q_l for t in _NEW_BRIEF_TRIGGERS)
    wants_peer = (
        wants_new_brief
        or "suggest one idea from the peer creative" in q_l
        or "borrow that angle" in q_l
        or "peer creative" in q_l
    )
    wants_retention = any(t in q_l for t in _RETENTION_TRIGGERS)
    wants_video_ts = any(t in q_l for t in _VIDEO_TS_TRIGGERS)
    wants_handoff = "decide what can go live today" in q_l
    wants_placement = any(t in q_l for t in _PLACEMENT_REVIEW_TRIGGERS)
    requires_llm = any(m in q_l for m in _LLM_REASONING_MARKERS)

    actions: list[str] = ["allocate_budget"]
    if wants_ab or "ab_test" in q_l or "a/b" in q_l or "comparison" in q_l:
        actions.append("analyze_or_propose_ab_test")
    if wants_new_brief:
        actions.append("create_new_creative_brief")
    elif wants_peer:
        actions.append("adapt_peer_creative")
    if wants_retention or wants_video_ts or wants_handoff or wants_placement:
        actions.append("inspect_creative")
    if "reference extract" in q_l or "peer" in q_l:
        actions.append("check_peer_benchmark")

    reqs_extracted: list[str] = []
    for pat in (
        r"Placement approval requires the shipped creative to use ([^.]+)\.",
        r"(?:must|required to)\s+(?:include|show|use|display)\s+([^.;]+)",
    ):
        for m in re.finditer(pat, q, re.I):
            val = m.group(1).strip()
            if val and val not in reqs_extracted:
                reqs_extracted.append(val)

    return RequestPolicyProfile(
        wants_ab_proposal=wants_ab,
        wants_new_creative_brief=wants_new_brief,
        wants_peer_adaptation=wants_peer,
        wants_creative_retention=wants_retention,
        wants_video_timestamp=wants_video_ts,
        wants_trafficking_handoff=wants_handoff,
        wants_placement_review=wants_placement,
        requires_llm_reasoning=requires_llm,
        intent_actions=actions,
        explicit_creative_requirements=reqs_extracted,
    )


def evaluate_secondary_operator(value: float, operator: str, limit: float) -> bool:
    """Evaluate all supported comparison operators deterministically."""
    if operator == "<=":
        return value <= limit + 1e-9
    if operator == "<":
        return value < limit - 1e-9
    if operator == ">=":
        return value >= limit - 1e-9
    if operator == ">":
        return value > limit + 1e-9
    raise ValueError(f"Unsupported secondary operator: {operator}")


def parse_multi_slot_quotes(
    reason: str,
    start_str: Optional[str],
    rev_days: int,
    unallocated_usd: float,
    deadline_str: Optional[str],
) -> list[tuple[str, float, int, int, int, str, bool]]:
    """Generalize extraction of named multi-option experiment slots (e.g. Standard/Accelerated or Option A/B)."""
    slots: list[tuple[str, float, int, int, int, str, bool]] = []
    # General pattern: "<Label> costs $X total, needs Y ... Z available per arm ... delivers R per arm per day"
    # or "<Label> costs $X total, needs Y per arm, can deliver R per arm per day, and has Z approved"
    clause_pat = re.compile(
        r"\b([A-Z][A-Za-z0-9_-]{1,24})\s+costs\s+\$([0-9]+(?:\.[0-9]+)?)\s+total([^.;]+)",
        re.I,
    )
    for m in clause_pat.finditer(reason):
        name = m.group(1)
        cost = float(m.group(2))
        body = m.group(3)
        m_need = re.search(r"needs\s+([0-9]+)", body, re.I)
        m_avail = re.search(r"(?:with\s+|has\s+)([0-9]+)\s+(?:available|approved)", body, re.I)
        if not m_avail:
            m_avail = re.search(r"([0-9]+)\s+(?:available|approved)\s+per\s+arm", body, re.I)
        m_rate = re.search(r"(?:delivers?|deliver)\s+([0-9]+)\s+per\s+arm\s+per\s+day", body, re.I)
        if not (m_need and m_avail and m_rate):
            continue
        need = int(m_need.group(1))
        avail_u = int(m_avail.group(1))
        rate = int(m_rate.group(1))
        if rate <= 0:
            continue
        deliv_days = math.ceil(need / rate)
        res_d = (
            (date.fromisoformat(start_str) + timedelta(days=deliv_days + rev_days)).isoformat()
            if start_str
            else ""
        )
        feasible = (
            unallocated_usd + 1e-9 >= cost
            and need <= avail_u
            and (not deadline_str or res_d <= deadline_str)
        )
        slots.append((name, cost, need, avail_u, rate, res_d, feasible))
    return slots
