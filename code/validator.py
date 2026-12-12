"""Strict output validator for schema, budget reconciliation, caps, eligibility, and cutoff."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from context_loader import DatasetContext
from evidence_resolver import get_case_scopes, get_latest_ad_limits
from models import MarketingRequest

REQUIRED_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

JSON_COLUMNS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]

VALID_STATUSES = {"confirmed", "pending", "unavailable", "partial_window", "projected"}


def validate_case_row(
    ctx: DatasetContext,
    req: MarketingRequest,
    row: dict[str, Any],
    preloaded_scopes: list[Any] | None = None,
    preloaded_limits: dict[tuple[str, str], Any] | None = None,
) -> list[str]:
    """Return list of validation errors for a single serialized/structured row."""
    errors: list[str] = []
    scope_list = preloaded_scopes if preloaded_scopes is not None else get_case_scopes(ctx, req.case_id)
    scopes = {s.scope_id: s for s in scope_list}
    ad_limits = (
        preloaded_limits
        if preloaded_limits is not None
        else get_latest_ad_limits(ctx, list(scopes.keys()), req.as_of)
    )

    allocs = row["allocations_json"]
    unalloc = float(row["unallocated_budget_usd"])
    dmetrics = row["decision_metrics_json"]
    crecs = row["creative_recommendations_json"]
    comps = row["comparisons_json"]
    erefs = row["evidence_refs_json"]
    rationale = row["rationale"]

    for name, val in [
        ("allocations_json", allocs),
        ("decision_metrics_json", dmetrics),
        ("creative_recommendations_json", crecs),
        ("comparisons_json", comps),
        ("evidence_refs_json", erefs),
    ]:
        if not isinstance(val, list):
            errors.append(f"{name} must be a list")

    # Budget reconciliation
    total_alloc = 0.0
    scope_totals: dict[str, float] = {}
    for a in allocs:
        amt = float(a.get("allocation_usd", -1))
        if amt < 0:
            errors.append(f"Negative allocation {amt}")
        total_alloc += amt
        sid = a.get("scope", {}).get("scope_id")
        aid = a.get("ad_variant_id")
        if sid not in scopes:
            errors.append(f"Allocation scope {sid} does not belong to {req.case_id}")
        else:
            sc = scopes[sid]
            if sc.eligible != 1:
                errors.append(f"Allocated to ineligible scope {sid}")
            scope_totals[sid] = scope_totals.get(sid, 0.0) + amt
            if sc.max_spend_usd is not None and scope_totals[sid] > sc.max_spend_usd + 1e-6:
                errors.append(f"Scope {sid} total {scope_totals[sid]} exceeds cap {sc.max_spend_usd}")
        lim = ad_limits.get((sid, aid))
        if lim and lim.max_spend_usd is not None and amt > lim.max_spend_usd + 1e-6:
            errors.append(f"Ad {aid} in {sid} allocation {amt} exceeds ad_limit {lim.max_spend_usd}")

    if unalloc < -1e-6:
        errors.append(f"Negative unallocated_budget_usd {unalloc}")
    if abs((total_alloc + unalloc) - req.budget_usd) > 1e-4:
        errors.append(
            f"Budget mismatch: alloc({total_alloc}) + unalloc({unalloc}) != budget({req.budget_usd})"
        )

    # Check decision_metrics structure & secondary limits on funded ads
    dm_by_key = {}
    for dm in dmetrics:
        sid = dm.get("scope", {}).get("scope_id")
        aid = dm.get("ad_variant_id")
        dm_by_key[(aid, sid)] = dm
        p = dm.get("primary", {})
        s = dm.get("secondary", {})
        if p.get("status") not in VALID_STATUSES:
            errors.append(f"Invalid primary status {p.get('status')}")
        if s.get("status") not in VALID_STATUSES:
            errors.append(f"Invalid secondary status {s.get('status')}")

    for a in allocs:
        key = (a.get("ad_variant_id"), a.get("scope", {}).get("scope_id"))
        dm = dm_by_key.get(key)
        if not dm:
            errors.append(f"Funded {key} missing from decision_metrics_json")
        else:
            if dm["primary"]["status"] != "confirmed":
                errors.append(f"Funded {key} primary status is {dm['primary']['status']}, not confirmed")
            if dm["secondary"]["meets_limit"] is not True:
                errors.append(f"Funded {key} secondary meets_limit={dm['secondary']['meets_limit']}")

    if not erefs:
        errors.append("evidence_refs_json is empty")
    if not rationale or not rationale.strip():
        errors.append("rationale is empty")

    return errors


def validate_csv_file(csv_path: str | Path, requests: list[MarketingRequest]) -> list[str]:
    """Validate final serialized CSV file against exact output contract."""
    errors: list[str] = []
    path = Path(csv_path)
    if not path.exists():
        return [f"Missing output file: {path}"]

    raw = path.read_bytes()
    if b"\r\n" in raw:
        errors.append("CSV contains CRLF line endings; LF required")

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != REQUIRED_COLUMNS:
            errors.append(f"Header mismatch: {header} != {REQUIRED_COLUMNS}")
            return errors
        rows = list(reader)

    expected_ids = [r.case_id for r in requests]
    if len(rows) != len(expected_ids):
        errors.append(f"Row count {len(rows)} != expected {len(expected_ids)}")

    seen_ids: list[str] = []
    for idx, row in enumerate(rows):
        if len(row) != len(REQUIRED_COLUMNS):
            errors.append(f"Row {idx} column count {len(row)} != 8")
            continue
        rec = dict(zip(REQUIRED_COLUMNS, row))
        seen_ids.append(rec["case_id"])
        for jcol in JSON_COLUMNS:
            cell = rec[jcol]
            if "\n" in cell or "\r" in cell:
                errors.append(f"{rec['case_id']} {jcol} contains newline")
            try:
                parsed = json.loads(cell)
                if not isinstance(parsed, list):
                    errors.append(f"{rec['case_id']} {jcol} is not a JSON array")
            except Exception as exc:
                errors.append(f"{rec['case_id']} {jcol} invalid JSON: {exc}")

    if set(seen_ids) != set(expected_ids) or len(seen_ids) != len(set(seen_ids)):
        errors.append("case_id set mismatch or duplicates found")

    return errors
