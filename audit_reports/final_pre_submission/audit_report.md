# Final Pre-Submission Verification & Release Audit

**Verdict:** `READY WITH DOCUMENTED LIMITATIONS`

## 1. Protected Artifact Hashes (Unchanged)
- `output.csv`: `9e477f64ba9194d5eb08b39577f1c8800c526dc18888971ccdd0f36d666c7159`
- `code.zip`: `be8d994912b8fb716e34ae06f435a8c390734917cbaa45c064d89fec90875923`
- `chat_transcript.zip`: `991a7567d43e142cfbe9b43c13aba7c01b49a7de3ba24133738dea02cf26838e`
- `dataset/marketing_requests.csv`: `d45e308cdb36840182453fe3453baa2040ae7262230ec956323349f5d8444719`

## 2. Deterministic Evaluation
- Command: `.venv/bin/python code/evaluation/main.py --output output.csv`
- Result: `PASS=500, FAIL=0` (`modes={'deterministic_only': 500}`), exit code `0`.

## 3. Full Test Suite
- Command: `.venv/bin/python -m pytest tests/ code/tests -v`
- Result: `61 passed, 1 deselected in 6.88s`, exit code `0`.
- Deselected test: `tests/test_openai_langgraph.py::test_live_openai_connectivity_and_structured_output` (`@pytest.mark.live`).

## 4. OpenAI Live Integration
- Command: `.venv/bin/python -m pytest code/tests/test_openai_langgraph.py -m live -v`
- Result: `1 skipped, 7 deselected in 3.24s`, exit code `0`.
- Live OpenAI execution was not verified in this session.

## 5. Submission Artifacts
- `output.csv`: 8 columns (`case_id`, `allocations_json`, `unallocated_budget_usd`, `decision_metrics_json`, `creative_recommendations_json`, `comparisons_json`, `evidence_refs_json`, `rationale`), 500 rows.
- `code.zip`: `testzip=None`, 25 files, 0 secrets.
- `chat_transcript.zip`: `testzip=None`, 2 files, 0 secrets.
