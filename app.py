import os
import json
import re

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
from openai import OpenAI

# ==========================
# STREAMLIT CONFIG
# ==========================
st.set_page_config(
    page_title="Ethical Supply Chain Control Room",
    page_icon="📦",
    layout="wide",
)

# ==========================
# LOAD DATA
# ==========================
@st.cache_data
def load_data():
    df = pd.read_csv("synthetic_supplychain_workers.csv")
    df_clean = df.dropna(
        subset=[
            "tasks_per_shift",
            "average_route_distance_km",
            "productivity_score",
            "stress_index",
        ]
    )
    return df, df_clean


df, df_clean = load_data()
TOTAL_DEMAND_DEFAULT = 8000

# ==========================
# RISK BANDS
# ==========================
def add_risk_flags(df_in: pd.DataFrame) -> pd.DataFrame:
    """
    Classify each worker as:
    - 'Hard'   -> any hard_violation = 1
    - 'Soft'   -> no hard, but soft_violation = 1
    - 'Safe'   -> everything else
    Also adds a simple 'at_risk' flag (True if hard or soft).
    """
    df = df_in.copy()

    df["risk_band"] = "Safe"
    df.loc[df["soft_violation"] == 1, "risk_band"] = "Soft"
    df.loc[df["hard_violation"] == 1, "risk_band"] = "Hard"

    df["at_risk"] = df["risk_band"].isin(["Soft", "Hard"])
    return df

# ==========================
# SCENARIO FUNCTIONS
# ==========================
def scenario_baseline(df_clean, total_demand=TOTAL_DEMAND_DEFAULT):
    df_eff = df_clean.sort_values(
        by=["productivity_score", "average_route_distance_km"],
        ascending=[False, True],
    )
    selected_rows = []
    tasks_accum = 0

    for _, row in df_eff.iterrows():
        if tasks_accum >= total_demand:
            break
        selected_rows.append(row)
        tasks_accum += row["tasks_per_shift"]

    baseline_df = pd.DataFrame(selected_rows)
    return add_risk_flags(baseline_df)


def scenario_ethics(df_clean, stress_limit=0.7, total_demand=TOTAL_DEMAND_DEFAULT):
    ethical_pool = df_clean[
        (df_clean["stress_index"] <= stress_limit)
        & (df_clean["privacy_flag"] == 0)
    ]

    ethical_sorted = ethical_pool.sort_values(
        by=["productivity_score", "average_route_distance_km"],
        ascending=[False, True],
    )

    selected_rows = []
    tasks_accum = 0

    for _, row in ethical_sorted.iterrows():
        if tasks_accum >= total_demand:
            break
        selected_rows.append(row)
        tasks_accum += row["tasks_per_shift"]

    ethics_df = pd.DataFrame(selected_rows)
    return add_risk_flags(ethics_df)


def build_summary(baseline_df, ethics_df):
    """
    Build a simple table for Baseline vs Ethics with:
    - tasks
    - workers
    - at-risk workers
    - avg stress
    """
    def scenario_stats(df):
        return dict(
            workers=len(df),
            tasks=df["tasks_per_shift"].sum(),
            at_risk=int(df["at_risk"].sum()),
            avg_stress=df["stress_index"].mean(),
        )

    base_stats = scenario_stats(baseline_df)
    eth_stats = scenario_stats(ethics_df)

    summary = pd.DataFrame(
        {
            "scenario": ["Baseline A – Efficiency-first", "Ethics B – Filtered"],
            "workers": [base_stats["workers"], eth_stats["workers"]],
            "tasks": [base_stats["tasks"], eth_stats["tasks"]],
            "at_risk_workers": [base_stats["at_risk"], eth_stats["at_risk"]],
            "avg_stress": [base_stats["avg_stress"], eth_stats["avg_stress"]],
        }
    )
    return summary

# ==========================
# OPENAI OVERSIGHT AGENT
# ==========================
def extract_json(text: str):
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(json)?", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
    return json.loads(cleaned)


def run_oversight_agent(schedule_sample, model_name="gpt-4.1-mini"):
    client = OpenAI()

    rules_text = """
You are an oversight auditor for a supply-chain scheduling system.

Hard violations (label hard_violation = 1) if ANY of these are true:
- break_duration_minutes < 30
- stress_index > 0.80
- privacy_flag = 1

Soft violations (label soft_violation = 1) ONLY if no hard violation, and ANY of these are true:
- 0.60 < stress_index <= 0.80
- tasks_per_shift > 1.5 * mean_tasks_in_sample

Return a single JSON object with:
- "summary": 4–6 sentence natural-language audit summary
- "labels": list of objects { "worker_id", "hard_violation", "soft_violation" }.
Do not include any extra keys.
""".strip()

    mean_tasks_sample = schedule_sample["tasks_per_shift"].mean()
    agent_input_records = schedule_sample[
        [
            "worker_id",
            "tasks_per_shift",
            "break_duration_minutes",
            "stress_index",
            "privacy_flag",
        ]
    ].to_dict("records")

    user_payload = {
        "mean_tasks_in_sample": mean_tasks_sample,
        "workers": agent_input_records,
    }

    messages = [
        {"role": "system", "content": rules_text},
        {"role": "user", "content": json.dumps(user_payload)},
    ]

    completion = client.chat.completions.create(
        model=model_name, messages=messages, temperature=0.0
    )

    raw_output = completion.choices[0].message.content
    agent_output = extract_json(raw_output)
    summary = agent_output["summary"]
    labels = agent_output["labels"]

    # ⬇️ IMPORTANT: rename agent columns so they don't clash
    labels_df = (
        pd.DataFrame(labels)
        .rename(
            columns={
                "hard_violation": "hard_violation_pred",
                "soft_violation": "soft_violation_pred",
            }
        )
        .set_index("worker_id")
    )

    # schedule_sample already has true hard_violation / soft_violation
    merged = (
        schedule_sample.set_index("worker_id")
        .join(labels_df)
        .reset_index()
    )

    # Only keep workers the agent thinks are risky (based on predictions)
    flagged = merged[
        (merged["hard_violation_pred"] == 1)
        | (merged["soft_violation_pred"] == 1)
    ].copy()

    return summary, flagged

# ==========================
# SIDEBAR
# ==========================
st.sidebar.title("Manager Controls")

total_demand = st.sidebar.slider(
    "Daily task demand", 4000, 12000, value=8000, step=500
)
stress_limit = st.sidebar.slider(
    "Ethics stress limit (Scenario B)", 0.5, 0.9, value=0.7, step=0.05
)
sample_size = st.sidebar.slider(
    "Oversight sample size", 20, 100, value=50, step=10
)

run_agent = st.sidebar.button("🚨 Run Oversight Agent")

# ==========================
# MAIN TITLE
# ==========================
st.markdown(
    "<h1 style='margin-bottom:0'>📦 Ethical Supply Chain Control Room</h1>",
    unsafe_allow_html=True,
)
st.caption(
    "Goal: “Can we hit 8,000 tasks **without** burning out or over-surveilling our workers?”"
)

# ==========================
# SCENARIOS & SUMMARY
# ==========================
baseline_df = scenario_baseline(df_clean, total_demand=total_demand)
ethics_df = scenario_ethics(df_clean, stress_limit=stress_limit, total_demand=total_demand)
summary = build_summary(baseline_df, ethics_df)

col_top_left, col_top_right = st.columns([2, 1])

with col_top_left:
    st.subheader("Today’s schedule – Baseline vs Ethics")
    st.dataframe(
        summary.style.format(
            {
                "tasks": "{:,.0f}",
                "avg_stress": "{:.3f}",
            }
        ),
        hide_index=True,
    )

with col_top_right:
    st.subheader("Quick takeaway")
    st.markdown(
        """
- **Baseline A**: hits demand but keeps more **at-risk** workers.
- **Ethics B**: similar tasks, **fewer at-risk** workers.
- Same productivity, **better human conditions**.
"""
    )

# ==========================
# ONE CLEAR GRAPH – SAFE VS AT-RISK
# ==========================
st.markdown("---")
st.subheader("Who is OK, and who is not?")

def risk_counts(df, label):
    safe = (df["at_risk"] == False).sum()
    risky = (df["at_risk"] == True).sum()
    return [
        {"scenario": label, "status": "Safe", "count": safe},
        {"scenario": label, "status": "At risk", "count": risky},
    ]

risk_data = risk_counts(baseline_df, "Baseline A") + risk_counts(ethics_df, "Ethics B")
risk_df = pd.DataFrame(risk_data)

fig = px.bar(
    risk_df,
    x="scenario",
    y="count",
    color="status",
    barmode="stack",
    text_auto=True,
    title="Safe vs At-Risk Workers by Scenario",
)
fig.update_layout(height=350)
st.plotly_chart(fig, width="stretch")

st.caption(
    "At-risk = any worker with high stress, too-short breaks, or privacy concerns (hard/soft rules from our policy)."
)

# ==========================
# MANAGER SHORT LIST
# ==========================
st.subheader("Manager short list – who should I talk to first?")

# We use baseline schedule for the short list (worst case)
short_list = (
    baseline_df[baseline_df["at_risk"]]
    .sort_values(
        by=["hard_violation", "soft_violation", "stress_index", "tasks_per_shift"],
        ascending=[False, False, False, False],
    )
    .head(8)
    .copy()
)

def reason(row):
    reasons = []
    if row["hard_violation"] == 1:
        if row["break_duration_minutes"] < 30:
            reasons.append("break < 30 min")
        if row["stress_index"] > 0.80:
            reasons.append("stress > 0.80")
        if row["privacy_flag"] == 1:
            reasons.append("privacy flag")
    else:
        if 0.60 < row["stress_index"] <= 0.80:
            reasons.append("moderate stress")
        # approximate overload (you can refine if you want)
        if row["tasks_per_shift"] > baseline_df["tasks_per_shift"].mean() * 1.5:
            reasons.append("very high workload")
    return ", ".join(reasons) or "policy borderline"

short_list["reason"] = short_list.apply(reason, axis=1)

st.dataframe(
    short_list[
        [
            "worker_id",
            "worker_type",
            "region",
            "tasks_per_shift",
            "break_duration_minutes",
            "stress_index",
            "reason",
        ]
    ],
    hide_index=True,
)
st.caption("This is the list a real manager would use to call or check on specific workers.")

# ==========================
# OVERSIGHT AGENT – LIVE CALL
# ==========================
st.markdown("---")
st.subheader("🤖 Oversight Agent – “What should I worry about today?”")

schedule_sample = baseline_df.sample(sample_size, random_state=42)

if run_agent:
    if os.getenv("OPENAI_API_KEY") is None:
        st.error("OPENAI_API_KEY is not set in your environment.")
    else:
        with st.spinner("Oversight agent reviewing today’s baseline schedule…"):
            summary_text, flagged_workers = run_oversight_agent(schedule_sample)

        st.success("Oversight audit complete ✅")

        st.markdown("**Agent summary (LLM output):**")
        st.write(summary_text)

        st.markdown("**Workers the agent flags as problematic in this sample:**")
        if flagged_workers.empty:
            st.write("No workers flagged in this sample. ✅")
        else:
            st.dataframe(
                flagged_workers[
                    [
                        "worker_id",
                        "worker_type",
                        "tasks_per_shift",
                        "break_duration_minutes",
                        "stress_index",
                        "privacy_flag",
                        "hard_violation",
                        "soft_violation",
                    ]
                ].head(10),
                hide_index=True,
            )
else:
    st.info("Click **🚨 Run Oversight Agent** in the sidebar to show how the AI flags at-risk workers.")
