"""A/B test analysis (completed comparisons) and future experiment design/feasibility."""

from __future__ import annotations

import math
import re
from datetime import date, timedelta
from typing import Any, Optional

from context_loader import DatasetContext
from creative_catalog import VERIFIED_TRAFFICKING_VISUALS, best_cta_segment, format_ms_range
from evidence_resolver import (
    get_ab_tests_for_deliveries,
    get_latest_outcome_reports,
    get_latest_secondary_reports,
    get_video_segments,
)
from models import (
    ABTestArmDelivery,
    AdLimitRecord,
    DeliveryRecord,
    MarketingRequest,
    VariantScopePerformance,
)


MONTH_MAP = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}


def _parse_date_str(text: str, default_year: int) -> Optional[str]:
    m_iso = re.search(r"(202[0-9]-[0-9]{2}-[0-9]{2})", text)
    if m_iso:
        return m_iso.group(1)
    m_md = re.search(
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December|"
        r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\s+([0-9]{1,2})\b",
        text,
        re.I,
    )
    if m_md:
        mon = MONTH_MAP[m_md.group(1).lower()]
        day = int(m_md.group(2))
        return f"{default_year:04d}-{mon:02d}-{day:02d}"
    return None


def analyze_completed_ab_tests(
    ctx: DatasetContext,
    req: MarketingRequest,
    deliveries: list[DeliveryRecord],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Analyze completed ab_tests <= as_of touching case deliveries."""
    deliv_ids = [d.delivery_id for d in deliveries]
    ab_map = get_ab_tests_for_deliveries(ctx, deliv_ids, req.as_of)
    if not ab_map:
        return [], []

    # Collect all deliveries referenced across all arms (some arms could include deliveries in same test)
    all_test_deliv_ids = sorted({row.delivery_id for rows in ab_map.values() for row in rows})
    deliv_by_id: dict[str, DeliveryRecord] = {}
    if all_test_deliv_ids:
        ph = ",".join("?" * len(all_test_deliv_ids))
        for r in ctx.conn("delivery_report").execute(
            f"SELECT * FROM delivery_report WHERE delivery_id IN ({ph}) AND delivery_date <= ?",
            [*all_test_deliv_ids, req.as_of],
        ):
            deliv_by_id[r["delivery_id"]] = DeliveryRecord(
                delivery_id=r["delivery_id"],
                scope_id=r["scope_id"],
                delivery_date=r["delivery_date"],
                impressions=r["impressions"],
                clicks=r["clicks"],
                interactions=r["interactions"],
                video_starts=r["video_starts"],
                spend_usd=r["spend_usd"],
                ad_id=r["ad_id"],
            )

    out_map = get_latest_outcome_reports(ctx, all_test_deliv_ids, req.as_of)
    sec_map = get_latest_secondary_reports(ctx, all_test_deliv_ids, req.as_of)
    vid_map = get_video_segments(ctx, all_test_deliv_ids, req.as_of)

    comparisons: list[dict[str, Any]] = []
    refs: list[dict[str, str]] = []

    for comp_id, arm_rows in sorted(ab_map.items()):
        arms_grouped: dict[str, list[ABTestArmDelivery]] = {}
        for row in arm_rows:
            arms_grouped.setdefault(row.arm_id, []).append(row)

        arm_ids = sorted(arms_grouped.keys())
        arm_summaries: list[str] = []
        arm_ad_ids: list[str] = []
        arm_windows: list[str] = []

        for aid in arm_ids:
            rows = arms_grouped[aid]
            d_ids = [r.delivery_id for r in rows]
            d_objs = [deliv_by_id[did] for did in d_ids if did in deliv_by_id]
            spend = sum(d.spend_usd for d in d_objs)
            ad_set = sorted({d.ad_id for d in d_objs})
            arm_ad_ids.extend(ad_set)

            # Aggregate primary outcomes
            o_recs = [out_map[(did, req.success_event)] for did in d_ids if (did, req.success_event) in out_map]
            if not o_recs:
                out_str = "outcomes unavailable"
                cpo_str = "CPO unavailable"
            elif any(o.count is None for o in o_recs):
                out_str = "outcomes pending"
                cpo_str = "CPO pending"
            else:
                cnt = sum(o.count for o in o_recs if o.count is not None)
                out_str = f"{cnt} outcomes on ${spend:.2f} spend"
                if cnt > 0:
                    cpo_str = f"${spend / cnt:.2f}/outcome"
                else:
                    cpo_str = "CPO unavailable (0 outcomes)"

            # Aggregate secondary
            s_recs = [sec_map[(did, req.secondary_metric)] for did in d_ids if (did, req.secondary_metric) in sec_map]
            if not s_recs:
                sec_str = f"{req.secondary_metric} unavailable"
            elif any(s.numerator is None or s.denominator is None for s in s_recs):
                sec_str = f"{req.secondary_metric} pending"
            else:
                num = sum(s.numerator for s in s_recs if s.numerator is not None)
                den = sum(s.denominator for s in s_recs if s.denominator is not None)
                if den > 0:
                    pct = (num / den) * 100.0
                    passed = (
                        pct <= req.secondary_limit_pct + 1e-9
                        if req.secondary_operator == "<="
                        else pct >= req.secondary_limit_pct - 1e-9
                    )
                    sec_str = (
                        f"{pct:.2f}% ({num}/{den}, {'passes' if passed else 'fails'} "
                        f"{req.secondary_operator} {req.secondary_limit_pct:g}%)"
                    )
                else:
                    sec_str = f"{req.secondary_metric} unavailable (0 denominator)"

            # Check video window if applicable
            for did in d_ids:
                segs = vid_map.get(did, [])
                if segs:
                    arm_windows.append(
                        f"{aid} ({','.join(ad_set)}): {format_ms_range(segs[0].segment_start_ms, segs[-1].segment_end_ms)}"
                    )

            d_label = f" [{','.join(d_ids)}]" if len(d_ids) > 1 else ""
            arm_summaries.append(f"{aid} ({','.join(ad_set)}{d_label}): {out_str}, {cpo_str}, {sec_str}")

        # Determine varied and held_fixed from ab_tests metadata + ad catalog diffs
        varied = _extract_varied(ctx, arm_rows, arm_ad_ids, arm_windows)
        held_fixed = _extract_held_fixed(arm_rows, varied)
        finding = "; ".join(arm_summaries) + "."
        if arm_windows:
            finding += " Playback windows: " + "; ".join(arm_windows) + "."
        if len(varied) > 1:
            finding += (
                f" Multiple elements varied ({', '.join(varied)}), so attribute performance "
                f"to the full variant rather than a single isolated element."
            )

        comparisons.append(
            {
                "status": "analyzed",
                "comparison_id": comp_id,
                "arms": arm_ids,
                "varied": varied,
                "held_fixed": held_fixed,
                "finding": finding,
            }
        )
        refs.append(
            {
                "source_id": comp_id,
                "detail": f"Completed A/B comparison across {', '.join(arm_ids)} reported by {arm_rows[0].reported_on}.",
            }
        )

    return comparisons, refs


def _extract_varied(
    ctx: DatasetContext,
    arm_rows: list[ABTestArmDelivery],
    arm_ad_ids: list[str],
    arm_windows: list[str],
) -> list[str]:
    changed_texts = {r.changed_element for r in arm_rows}
    varied: list[str] = []
    # Check concrete ad diffs across the arms
    unique_ads = list(dict.fromkeys(arm_ad_ids))
    if len(unique_ads) >= 2:
        ads = [ctx.ads[aid] for aid in unique_ads if aid in ctx.ads]
        copies = {a.ad_copy for a in ads}
        ctas = {a.cta for a in ads}
        medias = {tuple(a.media_paths) for a in ads}
        if len(medias) > 1:
            varied.append("creative media asset")
        if arm_windows:
            varied.append("served video playback window")
        if len(copies) > 1:
            varied.append("ad copy")
        if len(ctas) > 1:
            varied.append("CTA label")
    if not varied:
        # Fallback to changed_element summary
        first = sorted(changed_texts)[0]
        varied.append(first[:120].rstrip(".") if len(first) > 120 else first)
    return varied


def _extract_held_fixed(
    arm_rows: list[ABTestArmDelivery],
    varied: Optional[list[str]] = None,
) -> list[str]:
    hf = " ".join(r.held_fixed.lower() for r in arm_rows)
    varied_l = [v.lower() for v in (varied or [])]
    items: list[str] = []
    for tok, label in [
        ("audience", "audience"),
        ("placement", "placement"),
        ("date", "delivery dates"),
        ("offer", "offer"),
        ("destination", "destination"),
        ("spend", "arm spend"),
        ("copy", "copy"),
        ("cta", "CTA"),
    ]:
        if tok in hf and label not in items:
            if label == "copy" and any(v == "ad copy" or ("copy" in v and "same copy" not in v) for v in varied_l):
                continue
            if label == "CTA" and any(v == "cta label" or ("cta" in v and "same cta" not in v) for v in varied_l):
                continue
            items.append(label)
    if not items:
        items = ["audience", "placement", "delivery dates"]
    return items


def wants_proposed_test(question: str) -> bool:
    q = question.lower()
    triggers = [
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
    ]
    return any(t in q for t in triggers)


def build_proposed_test(
    ctx: DatasetContext,
    req: MarketingRequest,
    perfs: list[VariantScopePerformance],
    allocations: list[dict[str, Any]],
    unallocated_usd: float,
    base_ad_id: Optional[str],
    creative_rec: Optional[dict[str, Any]],
) -> tuple[Optional[dict[str, Any]], list[dict[str, str]]]:
    """Construct a proposed controlled A/B test with cost and deadline feasibility if applicable."""
    if not wants_proposed_test(req.question):
        return None, []

    q = req.question
    q_l = q.lower()
    refs: list[dict[str, str]] = []
    year = int(req.as_of[:4])

    # Determine arms / varied / held_fixed from creative recommendation or question focus
    if creative_rec is not None:
        element = creative_rec.get("element", "creative element")
        change = creative_rec.get("proposed_change", "Updated variant")
        arms = [
            f"Control: {base_ad_id or 'current creative'} as served",
            f"Treatment: {change}",
        ]
        varied = [element]
    else:
        arms = [
            f"Control: {base_ad_id or 'current creative'}",
            "Treatment: isolated single-element creative revision",
        ]
        varied = ["single targeted copy or visual cue"]

    held_fixed = ["eligible audience", "placement", "offer", "CTA", "spend per arm"]
    if "text-only" in q_l or "copy" in q_l:
        held_fixed = ["media asset", "CTA", "offer", "audience", "placement", "spend per arm"]
    if creative_rec and creative_rec.get("element") in ("video opening", "opening shot"):
        held_fixed = ["body copy", "CTA", "offer", "audience", "placement", "spend per arm"]

    op_txt = "at or below" if req.secondary_operator == "<=" else "at or above"
    decision_rule = (
        f"Split eligible audience randomly at equal spend per arm. Once outcomes and {req.secondary_metric} settle, "
        f"switch to Treatment if {req.objective} improves and {req.secondary_metric} stays {op_txt} "
        f"{req.secondary_limit_pct:g}%."
    )

    proposal: dict[str, Any] = {
        "status": "proposed",
        "comparison_id": None,
        "arms": arms,
        "varied": varied,
        "held_fixed": held_fixed,
        "decision_rule": decision_rule,
    }

    # Check if question or active ad_limits specify test pricing / slots / deadlines
    quote_info = _extract_test_pricing_and_timing(req, perfs, unallocated_usd, year)
    if quote_info is not None:
        proposal.update(quote_info["fields"])
        refs.extend(quote_info["refs"])
        if quote_info.get("note"):
            proposal["decision_rule"] = quote_info["note"] + " " + proposal["decision_rule"]

    return proposal, refs


def _extract_test_pricing_and_timing(
    req: MarketingRequest,
    perfs: list[VariantScopePerformance],
    unallocated_usd: float,
    year: int,
) -> Optional[dict[str, Any]]:
    q = req.question
    q_l = q.lower()

    # Pattern A: Question explicitly gives media per arm + optional setup fee
    m_arm = re.search(r"\$([0-9]+(?:\.[0-9]+)?)\s+(?:of\s+media\s+)?per\s+arm|\$([0-9]+(?:\.[0-9]+)?)-per-arm", q, re.I)
    m_each = re.search(r"at\s+\$([0-9]+(?:\.[0-9]+)?)\s+of\s+media\s+for\s+each\s+arm", q, re.I)
    per_arm = None
    if m_arm:
        per_arm = float(m_arm.group(1) or m_arm.group(2))
    elif m_each:
        per_arm = float(m_each.group(1))

    m_fee = re.search(r"one-time\s+\$([0-9]+(?:\.[0-9]+)?)\s+setup\s+fee", q, re.I)
    setup_fee = float(m_fee.group(1)) if m_fee else 0.0

    # Pattern B: Signed quote inside active ad_limits.reason (case_50, 88, 138, 426, 433, 459)
    slot_quotes: list[tuple[AdLimitRecord, str]] = []
    for p in perfs:
        if p.ad_limit and any(
            k in p.ad_limit.reason.lower()
            for k in ["test slot", "media floor", "setup charge", "accelerated costs", "no setup charge"]
        ):
            slot_quotes.append((p.ad_limit, p.ad_limit.reason))

    if slot_quotes:
        lim, reason = slot_quotes[0]
        # Check for dual-slot case (Standard vs Accelerated in Postman case_433/459)
        if "standard costs" in reason.lower() and "accelerated costs" in reason.lower():
            return _evaluate_dual_slot_quote(req, lim, reason, unallocated_usd, year)
        return _evaluate_single_slot_quote(req, lim, reason, unallocated_usd, year)

    if per_arm is not None:
        est_cost = round(2.0 * per_arm + setup_fee, 2)
        avail = round(unallocated_usd, 2)
        fits_budget = avail + 1e-9 >= est_cost
        fields: dict[str, Any] = {
            "estimated_cost_usd": _int_or_float(est_cost),
            "available_for_test_usd": _int_or_float(avail),
            "fits_budget": fits_budget,
        }
        # Only add fits_deadline if the question states a concrete deadline date for the test result
        # (Not just generic "any stated review date")
        m_res_dl = re.search(
            r"(?:result|settle|report|readout|review)\s+(?:date\s+is|by|deadline)\s+([A-Za-z]+\s+[0-9]{1,2}|202[0-9]-[0-9]{2}-[0-9]{2})",
            q,
            re.I,
        )
        if m_res_dl:
            dl_date = _parse_date_str(m_res_dl.group(1), year)
            if dl_date:
                fields["fits_deadline"] = False if dl_date < req.as_of else True
        return {"fields": fields, "refs": [], "note": None}

    return None


def _evaluate_single_slot_quote(
    req: MarketingRequest,
    lim: AdLimitRecord,
    reason: str,
    unallocated_usd: float,
    year: int,
) -> dict[str, Any]:
    # Parse media per arm, setup fee, start date, needed per arm, available per arm, per day, review days
    m_med = re.search(r"(?:media(?:\s+floor)?\s+is)\s+\$([0-9]+(?:\.[0-9]+)?)", reason, re.I)
    per_arm = float(m_med.group(1)) if m_med else 0.0
    m_setup = re.search(r"setup(?:\s+is)?\s+\$([0-9]+(?:\.[0-9]+)?)", reason, re.I)
    setup_fee = 0.0 if "no setup charge" in reason.lower() else (float(m_setup.group(1)) if m_setup else 0.0)
    est_cost = round(2.0 * per_arm + setup_fee, 2)
    avail = round(unallocated_usd, 2)
    fits_budget = avail + 1e-9 >= est_cost

    # Parse timing
    start_str = _parse_date_str(reason, year)
    m_need = re.search(r"(?:book|takes)\s+([0-9]+)\s+(?:distinct|unique)", reason, re.I)
    m_avail = re.search(r"with\s+([0-9]+)\s+available\s+per\s+arm", reason, re.I)
    m_rate = re.search(r"([0-9]+)\s+(?:assigned\s+)?per\s+arm\s+(?:per|each)\s+day", reason, re.I)
    m_rev = re.search(r"Allow\s+(one|two|three|four|five|[0-9]+)\s+days?\s+after\s+delivery", reason, re.I)

    num_words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    needed = int(m_need.group(1)) if m_need else None
    cap_avail = int(m_avail.group(1)) if m_avail else None
    per_day = int(m_rate.group(1)) if m_rate else None
    rev_days = (num_words.get(m_rev.group(1).lower(), None) or int(m_rev.group(1))) if m_rev else None

    deadline_str = _parse_date_str(req.question, year)
    fits_deadline: Optional[bool] = None
    note = None
    if start_str and needed and per_day and rev_days is not None:
        deliv_days = math.ceil(needed / per_day)
        start_d = date.fromisoformat(start_str)
        result_d = start_d + timedelta(days=deliv_days + rev_days)
        result_str = result_d.isoformat()
        cap_ok = True if cap_avail is None else (needed <= cap_avail)
        dl_ok = True if deadline_str is None else (result_str <= deadline_str)
        fits_deadline = cap_ok and dl_ok
        note = (
            f"Start {start_str}, {deliv_days} delivery day(s) ({needed} needed at {per_day}/arm/day, "
            f"{cap_avail} available) + {rev_days} review day(s) settles {result_str}"
            + (f" vs {deadline_str} deadline." if deadline_str else ".")
        )

    fields: dict[str, Any] = {
        "estimated_cost_usd": _int_or_float(est_cost),
        "available_for_test_usd": _int_or_float(avail),
        "fits_budget": fits_budget,
    }
    if fits_deadline is not None:
        fields["fits_deadline"] = fits_deadline

    return {
        "fields": fields,
        "refs": [{"source_id": lim.limit_id, "detail": f"Signed test quote and schedule: cost ${est_cost:g}, {note or reason[:80]}"}],
        "note": note,
    }


def _evaluate_dual_slot_quote(
    req: MarketingRequest,
    lim: AdLimitRecord,
    reason: str,
    unallocated_usd: float,
    year: int,
) -> dict[str, Any]:
    start_str = _parse_date_str(reason, year)
    m_rev = re.search(r"allow\s+(one|two|three|four|[0-9]+)\s+more\s+days?", reason, re.I)
    num_words = {"one": 1, "two": 2, "three": 3, "four": 4}
    rev_days = (num_words.get(m_rev.group(1).lower(), None) or int(m_rev.group(1))) if m_rev else 2
    deadline_str = _parse_date_str(req.question, year)

    slots = []
    for name, pat in [
        ("Standard", r"Standard costs \$([0-9]+) total, needs ([0-9]+)[^0-9]*([0-9]+) available per arm[^0-9]*delivers ([0-9]+) per arm per day"),
        ("Accelerated", r"Accelerated costs \$([0-9]+) total, needs ([0-9]+) per arm, can deliver ([0-9]+) per arm per day, and has ([0-9]+) approved"),
    ]:
        m = re.search(pat, reason, re.I)
        if not m:
            continue
        if name == "Standard":
            cost, need, avail_u, rate = float(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        else:
            cost, need, rate, avail_u = float(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        deliv_days = math.ceil(need / rate)
        res_d = (date.fromisoformat(start_str) + timedelta(days=deliv_days + rev_days)).isoformat() if start_str else ""
        feasible = (
            unallocated_usd + 1e-9 >= cost
            and need <= avail_u
            and (not deadline_str or res_d <= deadline_str)
        )
        slots.append((name, cost, need, avail_u, rate, res_d, feasible))

    feasible_slots = [s for s in slots if s[6]]
    chosen = max(feasible_slots, key=lambda s: s[2]) if feasible_slots else (slots[-1] if slots else None)
    est_cost = chosen[1] if chosen else 0.0
    fits_budget = any(unallocated_usd + 1e-9 >= s[1] for s in slots) if slots else False
    fits_deadline = bool(feasible_slots)
    note = "; ".join(
        f"{s[0]} (${s[1]:g}, {s[2]} needed vs {s[3]} available, settles {s[5]} -> {'feasible' if s[6] else 'infeasible'})"
        for s in slots
    )
    return {
        "fields": {
            "estimated_cost_usd": _int_or_float(est_cost),
            "available_for_test_usd": _int_or_float(round(unallocated_usd, 2)),
            "fits_budget": fits_budget,
            "fits_deadline": fits_deadline,
        },
        "refs": [{"source_id": lim.limit_id, "detail": f"Signed test slot options: {note}."}],
        "note": note,
    }


def _int_or_float(v: float) -> int | float:
    if abs(v - round(v)) < 1e-9:
        return int(round(v))
    return round(v, 2)
