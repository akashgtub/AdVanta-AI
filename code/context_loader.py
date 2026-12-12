"""Dataset loader for requests, campaign briefs, and SQLite databases."""

from __future__ import annotations

import csv
import glob
import os
import re
import sqlite3
from datetime import date
from pathlib import Path
from typing import Optional

from models import AdRecord, CampaignBrief, MarketingRequest


def is_valid_iso_date(value: str) -> bool:
    """Return True if value is a valid YYYY-MM-DD calendar date."""
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value.strip()):
        return False
    try:
        date.fromisoformat(value.strip())
        return True
    except ValueError:
        return False


class DatasetContext:
    """Read-only access to the kickoff dataset directory."""

    def __init__(self, dataset_dir: str | Path = "dataset") -> None:
        self.dataset_dir = Path(dataset_dir)
        self._conns: dict[str, sqlite3.Connection] = {}
        self.briefs: dict[str, CampaignBrief] = self._load_briefs()
        self.ads: dict[str, AdRecord] = self._load_ads()

    def conn(self, db_name: str) -> sqlite3.Connection:
        if db_name not in self._conns:
            path = self.dataset_dir / f"{db_name}.sqlite"
            c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            c.row_factory = sqlite3.Row
            self._conns[db_name] = c
        return self._conns[db_name]

    def close(self) -> None:
        for c in self._conns.values():
            c.close()
        self._conns.clear()

    def load_requests(self, filename: str = "marketing_requests.csv") -> list[MarketingRequest]:
        path = self.dataset_dir / filename
        out: list[MarketingRequest] = []
        with open(path, newline="", encoding="utf-8") as f:
            for idx, row in enumerate(csv.DictReader(f), start=1):
                cid = (row.get("case_id") or "").strip()
                as_of = (row.get("as_of") or "").strip()
                if not cid or not is_valid_iso_date(as_of):
                    raise ValueError(f"Malformed request row {idx}: invalid case_id={cid!r} or as_of={as_of!r}")
                try:
                    budget_usd = float(row["budget_usd"])
                    sec_limit = float(row["secondary_limit_pct"])
                    out_val = float(row["outcome_value_usd"]) if row["outcome_value_usd"] != "" else None
                    inc_val = float(row["incentive_cost_usd"]) if row["incentive_cost_usd"] != "" else None
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"Malformed numeric/required field in {cid}: {exc}") from exc
                out.append(
                    MarketingRequest(
                        case_id=cid,
                        campaign_id=row["campaign_id"],
                        question=row["question"],
                        as_of=as_of,
                        decision_deadline=row["decision_deadline"],
                        budget_usd=budget_usd,
                        objective=row["objective"],
                        success_event=row["success_event"],
                        outcome_value_usd=out_val,
                        incentive_cost_usd=inc_val,
                        secondary_metric=row["secondary_metric"],
                        secondary_operator=row["secondary_operator"],
                        secondary_limit_pct=sec_limit,
                    )
                )
        return out

    def _load_briefs(self) -> dict[str, CampaignBrief]:
        briefs: dict[str, CampaignBrief] = {}
        for p in sorted(glob.glob(str(self.dataset_dir / "campaign_briefs" / "*.md"))):
            text = Path(p).read_text(encoding="utf-8")
            cid_m = re.search(r"\*\*Campaign ID\*\*\s+`([^`]+)`", text)
            if not cid_m:
                continue
            cid = cid_m.group(1)
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            title = lines[0].lstrip("# ").strip() if lines else cid
            about = _extract_section(text, "What the campaign is about")
            primary_txt = _extract_bullet(text, "Primary metric")
            qual_txt = _extract_bullet(text, "Qualifying outcome")
            total_b = _extract_usd(_extract_bullet(text, "Total budget"))
            test_b = _extract_usd(_extract_bullet(text, "Testing allowance"))
            dl_txt = _extract_bullet(text, "Decision deadline")
            briefs[cid] = CampaignBrief(
                campaign_id=cid,
                title=title,
                file_path=os.path.relpath(p, self.dataset_dir.parent),
                about=about,
                primary_metric_text=primary_txt,
                qualifying_outcome_text=qual_txt,
                total_budget_usd=total_b,
                testing_allowance_usd=test_b,
                decision_deadline_text=dl_txt,
                raw_text=text,
            )
        return briefs

    def _load_ads(self) -> dict[str, AdRecord]:
        c = self.conn("ads")
        ads: dict[str, AdRecord] = {}
        for r in c.execute("SELECT * FROM ads"):
            raw_mp = r["media_path"] or ""
            media_paths = [ln.strip() for ln in raw_mp.splitlines() if ln.strip()]
            ads[r["ad_id"]] = AdRecord(
                ad_id=r["ad_id"],
                campaign_id=r["campaign_id"],
                ad_copy=r["ad_copy"] or "",
                cta=r["cta"] or "",
                media_paths=media_paths,
                ad_source=r["ad_source"],
                brand=r["brand"],
            )
        return ads


def _extract_section(text: str, heading: str) -> str:
    pat = rf"##\s+{re.escape(heading)}\s*\n+(.*?)(?=\n##|\Z)"
    m = re.search(pat, text, re.S)
    return m.group(1).strip() if m else ""


def _extract_bullet(text: str, label: str) -> str:
    pat = rf"-\s+\*\*{re.escape(label)}\*\*\s*(.*)"
    m = re.search(pat, text)
    return m.group(1).strip() if m else ""


def _extract_usd(text: str) -> Optional[float]:
    m = re.search(r"USD\s*([0-9]+(?:\.[0-9]+)?)", text)
    return float(m.group(1)) if m else None
