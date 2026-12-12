"""Independent tests for the isolated Streamlit UI and ui_helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from ui_helpers import load_system_overview, run_case_for_ui

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_streamlit_app_starts_without_api_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """App boots cleanly with no OPENAI_API_KEY, zero exceptions, and zero LLM calls."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    at = AppTest.from_file(str(REPO_ROOT / "streamlit_app.py"), default_timeout=20)
    at.run()
    assert not at.exception
    assert any("HackerRank Orchestrator" in t.value for t in at.title)
    assert any("ACTUAL DATASET CASE" in s.value for s in at.success)


def test_ui_helpers_existing_case_and_what_if_simulation() -> None:
    """Existing case and in-memory what-if simulation run deterministically without mutating artifacts."""
    out_before = hashlib.sha256((REPO_ROOT / "output.csv").read_bytes()).hexdigest()

    ov = load_system_overview()
    assert ov["scored_cases"] == 500
    assert ov["sample_cases"] == 37

    res_actual = run_case_for_ui("case_36", "marketing_requests.csv")
    assert res_actual["is_simulation"] is False
    assert res_actual["validation_errors"] == []
    assert res_actual["trace"]["decision_mode"] == "deterministic_only"
    assert res_actual["trace"]["token_usage"] == {}

    res_sim = run_case_for_ui("case_36", "marketing_requests.csv", budget_override=20.0)
    assert res_sim["is_simulation"] is True
    assert res_sim["validation_errors"] == []
    assert res_sim["total_allocated_usd"] + res_sim["unallocated_budget_usd"] == pytest.approx(20.0)

    out_after = hashlib.sha256((REPO_ROOT / "output.csv").read_bytes()).hexdigest()
    assert out_before == out_after


def test_ui_helpers_graceful_invalid_input_handling() -> None:
    """Invalid case_id, negative budget, and out-of-range secondary limit raise clean ValueError."""
    with pytest.raises(ValueError, match="Unknown case_id"):
        run_case_for_ui("nonexistent_case_999")
    with pytest.raises(ValueError, match="non-negative"):
        run_case_for_ui("case_36", budget_override=-50.0)
    with pytest.raises(ValueError, match="between 0 and 100"):
        run_case_for_ui("case_36", secondary_limit_override=150.0)
