"""Historical evidence resolver enforcing as_of cutoffs and snapshot precedence."""

from __future__ import annotations

import re
from typing import Optional

from context_loader import DatasetContext
from models import (
    ABTestArmDelivery,
    AdLimitRecord,
    DeliveryRecord,
    OutcomeReportRecord,
    SecondaryReportRecord,
    ScopeRecord,
    VideoSegmentRecord,
)


def get_case_scopes(ctx: DatasetContext, case_id: str) -> list[ScopeRecord]:
    rows = ctx.conn("case_scopes").execute(
        "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id", (case_id,)
    ).fetchall()
    return [_row_to_scope(r) for r in rows]


def get_scope_by_id(ctx: DatasetContext, scope_id: str) -> Optional[ScopeRecord]:
    row = ctx.conn("case_scopes").execute(
        "SELECT * FROM case_scopes WHERE scope_id = ?", (scope_id,)
    ).fetchone()
    return _row_to_scope(row) if row else None


def get_delivery_by_id(ctx: DatasetContext, delivery_id: str) -> Optional[DeliveryRecord]:
    row = ctx.conn("delivery_report").execute(
        "SELECT * FROM delivery_report WHERE delivery_id = ?", (delivery_id,)
    ).fetchone()
    return _row_to_delivery(row) if row else None


def get_deliveries_for_scopes(
    ctx: DatasetContext, scope_ids: list[str], as_of: str
) -> list[DeliveryRecord]:
    if not scope_ids:
        return []
    ph = ",".join("?" * len(scope_ids))
    rows = ctx.conn("delivery_report").execute(
        f"SELECT * FROM delivery_report WHERE scope_id IN ({ph}) AND delivery_date <= ? ORDER BY delivery_id",
        [*scope_ids, as_of],
    ).fetchall()
    return [_row_to_delivery(r) for r in rows]


def get_latest_outcome_reports(
    ctx: DatasetContext, delivery_ids: list[str], as_of: str
) -> dict[tuple[str, str], OutcomeReportRecord]:
    """Return latest snapshot <= as_of keyed by (delivery_id, event)."""
    if not delivery_ids:
        return {}
    ph = ",".join("?" * len(delivery_ids))
    rows = ctx.conn("outcome_reports").execute(
        f"""
        SELECT * FROM outcome_reports
        WHERE delivery_id IN ({ph}) AND reported_on <= ?
        ORDER BY reported_on ASC, report_id ASC
        """,
        [*delivery_ids, as_of],
    ).fetchall()
    latest: dict[tuple[str, str], OutcomeReportRecord] = {}
    for r in rows:
        rec = OutcomeReportRecord(
            report_id=r["report_id"],
            delivery_id=r["delivery_id"],
            event=r["event"],
            stage=r["stage"],
            count=r["count"],
            reported_on=r["reported_on"],
            settles_on=r["settles_on"],
            measurement_definition=r["measurement_definition"],
        )
        latest[(rec.delivery_id, rec.event)] = rec
    return latest


def get_all_outcome_reports_for_delivery(
    ctx: DatasetContext, delivery_id: str, as_of: str
) -> list[OutcomeReportRecord]:
    """Return latest snapshot <= as_of for each event of a single delivery."""
    return list(get_latest_outcome_reports(ctx, [delivery_id], as_of).values())


def get_latest_secondary_reports(
    ctx: DatasetContext, delivery_ids: list[str], as_of: str
) -> dict[tuple[str, str], SecondaryReportRecord]:
    """Return latest snapshot <= as_of keyed by (delivery_id, metric)."""
    if not delivery_ids:
        return {}
    ph = ",".join("?" * len(delivery_ids))
    rows = ctx.conn("secondary_reports").execute(
        f"""
        SELECT * FROM secondary_reports
        WHERE delivery_id IN ({ph}) AND reported_on <= ?
        ORDER BY reported_on ASC, report_id ASC
        """,
        [*delivery_ids, as_of],
    ).fetchall()
    latest: dict[tuple[str, str], SecondaryReportRecord] = {}
    for r in rows:
        rec = SecondaryReportRecord(
            report_id=r["report_id"],
            delivery_id=r["delivery_id"],
            metric=r["metric"],
            numerator=r["numerator"],
            denominator=r["denominator"],
            window_days=r["window_days"],
            reported_on=r["reported_on"],
            settles_on=r["settles_on"],
        )
        latest[(rec.delivery_id, rec.metric)] = rec
    return latest


def get_latest_ad_limits(
    ctx: DatasetContext, scope_ids: list[str], as_of: str
) -> dict[tuple[str, str], AdLimitRecord]:
    """Return latest ad_limit <= as_of keyed by (scope_id, ad_id)."""
    if not scope_ids:
        return {}
    ph = ",".join("?" * len(scope_ids))
    rows = ctx.conn("ad_limits").execute(
        f"""
        SELECT * FROM ad_limits
        WHERE scope_id IN ({ph}) AND reported_on <= ?
        ORDER BY reported_on ASC, effective_on ASC, limit_id ASC
        """,
        [*scope_ids, as_of],
    ).fetchall()

    grouped: dict[tuple[str, str], list[AdLimitRecord]] = {}
    for r in rows:
        reason = r["reason"] or ""
        indiv = "indivisible booking" in reason.lower() or "no partial placement" in reason.lower()
        contrib = _parse_signed_contribution(reason)
        rec = AdLimitRecord(
            limit_id=r["limit_id"],
            scope_id=r["scope_id"],
            ad_id=r["ad_id"],
            max_spend_usd=r["max_spend_usd"],
            remaining_capacity=r["remaining_capacity"],
            effective_on=r["effective_on"],
            reported_on=r["reported_on"],
            reason=reason,
            is_indivisible_block=indiv,
            signed_contribution_usd=contrib,
        )
        grouped.setdefault((rec.scope_id, rec.ad_id), []).append(rec)

    resolved: dict[tuple[str, str], AdLimitRecord] = {}
    for key, recs in grouped.items():
        # Prefer records effective on or before as_of; if only future-effective records exist, keep latest reported.
        eff_now = [x for x in recs if x.effective_on <= as_of]
        chosen = eff_now[-1] if eff_now else recs[-1]
        # Note: if an earlier record had a signed contribution and a later non-future record superseded it, chosen has it.
        resolved[key] = chosen
    return resolved


def get_video_segments(
    ctx: DatasetContext, delivery_ids: list[str], as_of: str
) -> dict[str, list[VideoSegmentRecord]]:
    if not delivery_ids:
        return {}
    ph = ",".join("?" * len(delivery_ids))
    rows = ctx.conn("video_segment_metrics").execute(
        f"""
        SELECT * FROM video_segment_metrics
        WHERE delivery_id IN ({ph}) AND reported_on <= ?
        ORDER BY segment_start_ms ASC, segment_report_id ASC
        """,
        [*delivery_ids, as_of],
    ).fetchall()
    out: dict[str, list[VideoSegmentRecord]] = {}
    for r in rows:
        rec = VideoSegmentRecord(
            segment_report_id=r["segment_report_id"],
            delivery_id=r["delivery_id"],
            segment_start_ms=r["segment_start_ms"],
            segment_end_ms=r["segment_end_ms"],
            playbacks_at_start=r["playbacks_at_start"],
            playbacks_at_end=r["playbacks_at_end"],
            cta_clicks=r["cta_clicks"],
            reported_on=r["reported_on"],
        )
        out.setdefault(rec.delivery_id, []).append(rec)
    return out


def get_ab_tests_for_deliveries(
    ctx: DatasetContext, delivery_ids: list[str], as_of: str
) -> dict[str, list[ABTestArmDelivery]]:
    """Return comparison_id -> arm deliveries for any comparison touching delivery_ids with reported_on <= as_of."""
    if not delivery_ids:
        return {}
    ph = ",".join("?" * len(delivery_ids))
    comp_rows = ctx.conn("ab_tests").execute(
        f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({ph}) AND reported_on <= ?",
        [*delivery_ids, as_of],
    ).fetchall()
    comp_ids = [r["comparison_id"] for r in comp_rows]
    if not comp_ids:
        return {}
    cph = ",".join("?" * len(comp_ids))
    all_rows = ctx.conn("ab_tests").execute(
        f"""
        SELECT * FROM ab_tests
        WHERE comparison_id IN ({cph}) AND reported_on <= ?
        ORDER BY comparison_id ASC, arm_id ASC, delivery_id ASC
        """,
        [*comp_ids, as_of],
    ).fetchall()
    out: dict[str, list[ABTestArmDelivery]] = {}
    for r in all_rows:
        out.setdefault(r["comparison_id"], []).append(
            ABTestArmDelivery(
                comparison_id=r["comparison_id"],
                arm_id=r["arm_id"],
                delivery_id=r["delivery_id"],
                assignment_method=r["assignment_method"],
                changed_element=r["changed_element"],
                held_fixed=r["held_fixed"],
                reported_on=r["reported_on"],
            )
        )
    return out


def _parse_signed_contribution(reason: str) -> Optional[float]:
    m = re.search(
        r"Contribution is \$([0-9]+(?:\.[0-9]+)?)\s+per qualifying",
        reason,
        re.IGNORECASE,
    )
    if m:
        return float(m.group(1))
    return None


def _row_to_scope(r) -> ScopeRecord:
    return ScopeRecord(
        scope_id=r["scope_id"],
        case_id=r["case_id"],
        country=r["country"],
        region=r["region"],
        audience=r["audience"],
        platform=r["platform"],
        channel=r["channel"],
        device=r["device"],
        os=r["os"],
        language=r["language"],
        age_band=r["age_band"],
        eligible=r["eligible"],
        max_spend_usd=r["max_spend_usd"],
    )


def _row_to_delivery(r) -> DeliveryRecord:
    return DeliveryRecord(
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
