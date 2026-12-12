"""Enterprise White & Blue SaaS Analytics Dashboard for HackerRank Orchestrator."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from ui_helpers import (
    VALID_OBJECTIVES,
    list_case_requests,
    load_system_overview,
    run_case_for_ui,
)

st.set_page_config(
    page_title="HackerRank Orchestrator · Marketing Decision Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #F5F8FF;
        color: #475569;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #DBEAFE;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }
    h1, h2, h3, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
        color: #172554 !important;
        letter-spacing: -0.015em;
    }
    p, li, .stMarkdown p {
        color: #475569;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #DBEAFE;
        border-top: 3px solid #2563EB;
        padding: 1rem 1.15rem;
        border-radius: 12px;
        box-shadow: 0 1px 3px rgba(30, 58, 138, 0.06);
    }
    div[data-testid="stMetricLabel"] {
        color: #64748B !important;
        font-weight: 600;
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    div[data-testid="stMetricValue"] {
        color: #172554 !important;
        font-weight: 700;
    }
    .saas-card {
        background-color: #FFFFFF;
        border: 1px solid #DBEAFE;
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 1px 3px rgba(30, 58, 138, 0.05);
        margin-bottom: 1rem;
    }
    .saas-badge-blue {
        display: inline-block;
        background-color: #EFF6FF;
        color: #1E3A8A;
        border: 1px solid #DBEAFE;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
        background-color: #FFFFFF;
        padding: 0.35rem;
        border-radius: 10px;
        border: 1px solid #DBEAFE;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #475569;
        font-weight: 600;
        padding: 0.45rem 0.9rem;
    }
    .stTabs [aria-selected="true"] {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
    }
    div[data-testid="stDataFrame"] {
        background-color: #FFFFFF;
        border: 1px solid #DBEAFE;
        border-radius: 10px;
        overflow: hidden;
    }
    .stDownloadButton > button, .stButton > button {
        background-color: #2563EB;
        color: #FFFFFF;
        border: 1px solid #1E3A8A;
        border-radius: 8px;
        font-weight: 600;
    }
    .stDownloadButton > button:hover, .stButton > button:hover {
        background-color: #1E3A8A;
        color: #FFFFFF;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Header
st.title("HackerRank Orchestrator · Marketing Decision Analytics")
st.markdown(
    '<span class="saas-badge-blue">Deterministic LangGraph + SQLite Engine · Offline Mode ($0.00 Live API Spend)</span>',
    unsafe_allow_html=True,
)
st.write("")

try:
    overview = load_system_overview()
except Exception as exc:
    st.error(f"Failed to load dataset overview: {exc}")
    st.stop()

# Sidebar: Campaign Explorer & What-If Controls
with st.sidebar:
    st.markdown("### Campaign Explorer")
    st.caption("Select a dataset request or run an isolated in-memory what-if simulation.")

    dataset_choice = st.selectbox(
        "Request Dataset",
        options=["marketing_requests.csv", "sample_marketing_requests.csv"],
        format_func=lambda x: "Scored Requests (500)" if x == "marketing_requests.csv" else "Sample Requests (37)",
    )
    requests = list_case_requests(dataset_choice)
    req_by_id = {r.case_id: r for r in requests}

    selected_case_id = st.selectbox("Case ID", options=[r.case_id for r in requests])
    base_req = req_by_id[selected_case_id]

    st.divider()
    st.markdown("### What-If Simulation")
    objective = st.selectbox(
        "Campaign Objective",
        options=list(VALID_OBJECTIVES),
        index=list(VALID_OBJECTIVES).index(base_req.objective),
    )
    budget_usd = st.number_input(
        "Budget (USD)",
        min_value=0.0,
        max_value=1_000_000.0,
        value=float(base_req.budget_usd),
        step=10.0,
    )
    sec_limit = st.number_input(
        f"Secondary Limit ({base_req.secondary_metric} {base_req.secondary_operator} %)",
        min_value=0.0,
        max_value=100.0,
        value=float(base_req.secondary_limit_pct),
        step=1.0,
    )
    question_text = st.text_area(
        "Campaign Brief / Request Prompt",
        value=base_req.question,
        height=115,
    )

try:
    result = run_case_for_ui(
        selected_case_id,
        dataset_choice,
        objective_override=objective,
        budget_override=budget_usd,
        secondary_limit_override=sec_limit,
        question_override=question_text,
    )
except Exception as exc:
    st.error(f"Input or execution error: {exc}")
    st.stop()

req = result["request"]
row = result["row"]
trace = result["trace"]

# 1. Overview KPIs
st.markdown("### 1. Overview")
ov1, ov2, ov3, ov4 = st.columns(4)
ov1.metric("Scored Requests", overview["scored_cases"])
ov2.metric("Campaign Briefs", overview["campaign_briefs"])
ov3.metric("Ads Catalog", overview["ads_catalog"])
ov4.metric("Validation Status", "PASS" if not result["validation_errors"] else f"FAIL ({len(result['validation_errors'])})")

if result["is_simulation"]:
    st.warning("**CUSTOM WHAT-IF SIMULATION** — Executed in-memory with sidebar overrides; `dataset/` and `output.csv` remain untouched.")
else:
    st.success(f"**ACTUAL DATASET CASE (`{selected_case_id}`)** — Executed deterministically from `dataset/{dataset_choice}`.")

# 2. Campaign Explorer Context Card
st.markdown("### 2. Campaign Explorer")
st.markdown(
    f"""
    <div class="saas-card">
        <strong style="color:#172554;">{req.campaign_id} — {result['brief_title']}</strong><br/>
        <span style="color:#64748B;font-size:0.9rem;">
            Objective: <b>{req.objective}</b> &nbsp;|&nbsp;
            Cutoff (<code>as_of</code>): <b>{req.as_of}</b> &nbsp;|&nbsp;
            Deadline: <b>{req.decision_deadline}</b> &nbsp;|&nbsp;
            Secondary: <b>{req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct:g}%</b>
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)
with st.expander("Campaign Brief Summary", expanded=False):
    st.write(result["brief_about"])

# Budget KPIs
total_b = float(req.budget_usd)
alloc_b = result["total_allocated_usd"]
unalloc_b = result["unallocated_budget_usd"]
util_pct = (alloc_b / total_b * 100.0) if total_b > 0 else 0.0

b1, b2, b3 = st.columns(3)
b1.metric("Request Budget", f"${total_b:,.2f}")
b2.metric("Allocated Budget", f"${alloc_b:,.2f}", f"{util_pct:.1f}% utilized")
b3.metric("Unallocated Budget", f"${unalloc_b:,.2f}")

tab_alloc, tab_metrics, tab_evidence, tab_timeline, tab_val = st.tabs([
    "3. Budget Allocation",
    "4. Decision Analytics",
    "5. Evidence Explorer",
    "6. Execution Timeline",
    "7. Validation Results",
])

with tab_alloc:
    c_left, c_right = st.columns([2, 1])
    with c_left:
        st.subheader("Channel-Wise Budget Allocation")
        if result["channel_allocations"]:
            st.dataframe(pd.DataFrame(result["channel_allocations"]), use_container_width=True, hide_index=True)
        else:
            st.info("No eligible placement cleared all constraints; 100% of budget remains unallocated.")
    with c_right:
        st.subheader("Allocated vs. Unallocated")
        budget_df = pd.DataFrame({"Category": ["Allocated", "Unallocated"], "USD": [alloc_b, unalloc_b]})
        chart = (
            alt.Chart(budget_df)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=48)
            .encode(
                x=alt.X("Category:N", title=None, axis=alt.Axis(labelAngle=0, labelColor="#172554")),
                y=alt.Y("USD:Q", title="USD ($)", axis=alt.Axis(labelColor="#475569", gridColor="#DBEAFE")),
                color=alt.Color(
                    "Category:N",
                    scale=alt.Scale(domain=["Allocated", "Unallocated"], range=["#2563EB", "#93C5FD"]),
                    legend=None,
                ),
                tooltip=["Category", "USD"],
            )
            .properties(height=240, background="#FFFFFF")
        )
        st.altair_chart(chart, use_container_width=True)

with tab_metrics:
    st.subheader("Primary & Secondary Decision Metrics")
    dm_rows = []
    for dm in row["decision_metrics_json"]:
        p = dm["primary"]
        s = dm["secondary"]
        dm_rows.append({
            "ad_variant_id": dm["ad_variant_id"],
            "scope_id": dm["scope"]["scope_id"],
            "spend_usd": dm.get("spend_usd"),
            "outcomes": dm.get("qualifying_outcomes"),
            "primary_metric": p["name"],
            "primary_value": p["value"],
            "primary_status": p["status"],
            "secondary_metric": s["name"],
            "secondary_pct": s["value"],
            "secondary_status": s["status"],
            "meets_limit": s["meets_limit"],
        })
    if dm_rows:
        st.dataframe(pd.DataFrame(dm_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No eligible scope deliveries found on or before as_of.")

    st.subheader("Decision Rationale")
    st.markdown(f'<div class="saas-card">{row["rationale"]}</div>', unsafe_allow_html=True)

with tab_evidence:
    col_cr, col_ab = st.columns(2)
    with col_cr:
        st.subheader("Creative Recommendations")
        if row["creative_recommendations_json"]:
            st.json(row["creative_recommendations_json"])
        else:
            st.caption("No creative recommendations generated for this request.")
    with col_ab:
        st.subheader("A/B Comparisons")
        if row["comparisons_json"]:
            st.json(row["comparisons_json"])
        else:
            st.caption("No A/B comparisons applicable to this request.")

    st.subheader("Traceable Evidence References")
    st.dataframe(pd.DataFrame(row["evidence_refs_json"]), use_container_width=True, hide_index=True)

with tab_timeline:
    st.subheader("LangGraph Execution Timeline")
    st.write(" **->** ".join(f"`{n}`" for n in trace.get("node_history", [])))
    if trace.get("node_timings_ms"):
        t_df = pd.DataFrame([{"Node": k, "Latency (ms)": v} for k, v in trace["node_timings_ms"].items()])
        t_chart = (
            alt.Chart(t_df)
            .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, color="#2563EB")
            .encode(
                y=alt.Y("Node:N", sort=None, title=None, axis=alt.Axis(labelColor="#172554")),
                x=alt.X("Latency (ms):Q", axis=alt.Axis(labelColor="#475569", gridColor="#DBEAFE")),
                tooltip=["Node", "Latency (ms)"],
            )
            .properties(height=240, background="#FFFFFF")
        )
        st.altair_chart(t_chart, use_container_width=True)
        st.dataframe(t_df, use_container_width=True, hide_index=True)

with tab_val:
    st.subheader("Constraint Validation Results")
    if not result["validation_errors"]:
        st.success("All schema, budget reconciliation, scope/ad cap, and secondary constraints passed.")
    else:
        for err in result["validation_errors"]:
            st.error(err)

    st.subheader("Export Verified Results")
    d1, d2 = st.columns(2)
    d1.download_button(
        "Download Case Output (CSV)",
        data=result["csv_text"],
        file_name=f"{req.case_id}_output.csv",
        mime="text/csv",
    )
    d2.download_button(
        "Download Full Trace & Output (JSON)",
        data=result["json_text"],
        file_name=f"{req.case_id}_result.json",
        mime="application/json",
    )
