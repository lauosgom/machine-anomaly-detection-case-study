"""
============================================================
Machine Anomaly Detection — Streamlit Dashboard
============================================================
Run:  streamlit run dashboard.py
============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Page config ───────────────────────────────────────────
st.set_page_config(
    page_title="Machine Anomaly Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Theme colours ─────────────────────────────────────────
TIER_COLORS = {
    "critical": "#E63946",
    "high":     "#F4A261",
    "monitor":  "#2A9D8F",
    "normal":   "#457B9D",
}

TIER_ICONS = {
    "critical": "🔴",
    "high":     "🟠",
    "monitor":  "🟡",
    "normal":   "🟢",
}

# ════════════════════════════════════════════════════════════
# DATA — Synthetic representative dataset
# (Replace with your real pipeline outputs in production)
# ════════════════════════════════════════════════════════════

from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"

@st.cache_data
def load_data():
    summary = pd.read_csv(DATA_DIR / "anomaly_summary.csv")
    ts_df   = pd.read_csv(DATA_DIR / "df_result.csv", parse_dates=["date"])
    return summary, ts_df


summary_df, ts_df = load_data()


# ════════════════════════════════════════════════════════════
# SIDEBAR — Filters
# ════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("##Filters")

    selected_tiers = st.multiselect(
        "Risk Tier",
        options=["critical", "high", "monitor", "normal"],
        default=["critical", "high", "monitor", "normal"],
    )

    selected_co2 = st.multiselect(
        "CO2 Tank Type",
        options=["10 lb", "20 lb"],
        default=["10 lb", "20 lb"],
    )

    st.markdown("---")
    st.markdown("### Tier Guide")
    for tier, color in TIER_COLORS.items():
        if tier != "normal":
            st.markdown(
                f"<span style='color:{color}; font-weight:600'>{TIER_ICONS[tier]} "
                f"{tier.capitalize()}</span>",
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.caption("Machine Anomaly Detection v1.0")


# ── Filtered data ─────────────────────────────────────────
mask = (
    summary_df["risk_tier"].isin(selected_tiers) &
    summary_df["co2_type"].isin(selected_co2)
)
filtered = summary_df[mask].copy()


# ════════════════════════════════════════════════════════════
# HEADER
# ════════════════════════════════════════════════════════════

st.markdown(
    "<h1 style='margin-bottom:0'>Machine Anomaly Dashboard</h1>"
    "<p style='color:#888; margin-top:4px'>Fleet-wide anomaly monitoring — 75 machines · ~10 weeks</p>",
    unsafe_allow_html=True,
)
st.markdown("---")


# ════════════════════════════════════════════════════════════
# KPI ROW
# ════════════════════════════════════════════════════════════

kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)

total      = summary_df["unit_id"].nunique()
n_critical = (summary_df["risk_tier"] == "critical").sum()
n_high     = (summary_df["risk_tier"] == "high").sum()
n_monitor  = (summary_df["risk_tier"] == "monitor").sum()
n_normal   = (summary_df["risk_tier"] == "normal").sum()

with kpi1:
    st.metric("Total Machines", total)
with kpi2:
    st.metric("🔴 Critical", n_critical, delta=None)
with kpi3:
    st.metric("🟠 High", n_high)
with kpi4:
    st.metric("🟡 Monitor", n_monitor)
with kpi5:
    st.metric("🟢 Normal", n_normal)

st.markdown("---")


# ════════════════════════════════════════════════════════════
# MAIN CONTENT — Tabs
# ════════════════════════════════════════════════════════════

tab_fleet, tab_machines, tab_detail = st.tabs(
    ["Fleet Overview", "Machine Registry", "Machine Detail"]
)


# ── Tab 1: Fleet Overview ─────────────────────────────────
with tab_fleet:

    col_left, col_right = st.columns([1, 1])

    # Donut chart
    with col_left:
        st.subheader("Risk Distribution")
        tier_counts = summary_df["risk_tier"].value_counts().reset_index()
        tier_counts.columns = ["risk_tier", "count"]
        tier_counts["color"] = tier_counts["risk_tier"].map(TIER_COLORS)

        fig_donut = px.pie(
            tier_counts,
            names="risk_tier",
            values="count",
            color="risk_tier",
            color_discrete_map=TIER_COLORS,
            hole=0.55,
        )
        fig_donut.update_traces(
            textposition="outside",
            textinfo="label+value",
            hovertemplate="%{label}: %{value} machines (%{percent})<extra></extra>",
        )
        fig_donut.update_layout(
            showlegend=False,
            margin=dict(t=10, b=10, l=10, r=10),
            height=320,
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    # Anomaly days distribution
    with col_right:
        st.subheader("Anomaly Days per Machine")
        fig_hist = px.histogram(
            summary_df,
            x="anomaly_days",
            color="risk_tier",
            color_discrete_map=TIER_COLORS,
            nbins=15,
            labels={"anomaly_days": "Anomaly Days", "count": "# Machines"},
        )
        fig_hist.update_layout(
            bargap=0.1,
            legend_title="Risk Tier",
            height=320,
            margin=dict(t=10, b=10),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    st.markdown("---")

    col_a, col_b = st.columns([1, 1])

    # Failure mode breakdown
    with col_a:
        st.subheader("Failure Mode Breakdown")
        flagged = summary_df[summary_df["risk_tier"] != "normal"]
        mode_counts = flagged["failure_mode"].value_counts().reset_index()
        mode_counts.columns = ["failure_mode", "count"]
        fig_bar = px.bar(
            mode_counts,
            x="count",
            y="failure_mode",
            orientation="h",
            color="count",
            color_continuous_scale=["#457B9D", "#E63946"],
            labels={"count": "Machines", "failure_mode": ""},
        )
        fig_bar.update_layout(
            coloraxis_showscale=False,
            height=280,
            margin=dict(t=10, b=10),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # CO2 type breakdown per tier
    with col_b:
        st.subheader("Risk by CO2 Tank Type")
        cross = (
            summary_df.groupby(["co2_type", "risk_tier"])["unit_id"]
            .count()
            .reset_index(name="count")
        )
        fig_cross = px.bar(
            cross,
            x="co2_type",
            y="count",
            color="risk_tier",
            color_discrete_map=TIER_COLORS,
            barmode="group",
            labels={"co2_type": "CO2 Tank", "count": "# Machines"},
        )
        fig_cross.update_layout(height=280, margin=dict(t=10, b=10))
        st.plotly_chart(fig_cross, use_container_width=True)

    # Scatter: anomaly rate vs max trend pct
    st.subheader("Anomaly Score vs. Trend Magnitude")
    flagged_all = summary_df[summary_df["risk_tier"] != "normal"].copy()

    fig_scatter = px.scatter(
        flagged_all,
        x="anomaly_rate",
        y="max_trend_pct",
        color="risk_tier",
        color_discrete_map=TIER_COLORS,
        size="anomaly_days",
        hover_data=["unit_id", "failure_mode", "co2_type"],
        labels={
            "anomaly_rate":  "Anomaly Rate",
            "max_trend_pct": "Max Trend % Change",
        },
        size_max=30,
    )
    fig_scatter.update_layout(height=380, margin=dict(t=10, b=10))
    st.plotly_chart(fig_scatter, use_container_width=True)


# ── Tab 2: Machine Registry ────────────────────────────────
with tab_machines:
    st.subheader("Machine Registry")

    # Tier tiles by category
    for tier in ["critical", "high", "monitor", "normal"]:
        tier_df = filtered[filtered["risk_tier"] == tier].sort_values(
            "anomaly_days", ascending=False
        )
        if tier_df.empty:
            continue

        color = TIER_COLORS[tier]
        icon  = TIER_ICONS[tier]

        st.markdown(
            f"<h3 style='color:{color}; border-left: 4px solid {color}; "
            f"padding-left: 10px'>{icon} {tier.upper()} — {len(tier_df)} machine(s)</h3>",
            unsafe_allow_html=True,
        )

        if tier == "normal":
            # Compact grid for normal machines
            ids = tier_df["unit_id"].tolist()
            cols = st.columns(6)
            for i, uid in enumerate(ids):
                with cols[i % 6]:
                    st.markdown(
                        f"<div style='background:#1e3a4a; border-radius:6px; "
                        f"padding:6px 8px; margin:3px; font-size:12px; "
                        f"text-align:center; color:#a8d8ea'>{uid}</div>",
                        unsafe_allow_html=True,
                    )
        else:
            card_cols = st.columns(min(len(tier_df), 3))
            for i, (_, row) in enumerate(tier_df.iterrows()):
                with card_cols[i % 3]:
                    trend_text = f"📈 {row['trending_sensors']}" if row["trending_sensors"] not in [0, "none", "0"] else ""
                    st.markdown(
                        f"**{row['unit_id']}**  \n"
                        f"{row['co2_type']} · {row['failure_mode']}  \n"
                        f"⚠️ `{row['anomaly_days']} anomaly days` &nbsp; "
                        f"📉 `{float(row['anomaly_rate']):.1%} rate` &nbsp; {trend_text}",
                        unsafe_allow_html=True,
                )
                st.divider()

        st.markdown("<br>", unsafe_allow_html=True)

    # Full data table
    with st.expander("📄 Full Data Table"):
        display_cols = [
            "unit_id", "co2_type", "risk_tier", "anomaly_days",
            "anomaly_rate", "failure_mode", "trending_sensors", "max_trend_pct",
        ]
        st.dataframe(
            filtered.sort_values(["priority", "anomaly_days"], ascending=[True, False])[display_cols],
            use_container_width=True,
            hide_index=True,
        )


# ── Tab 3: Machine Detail ──────────────────────────────────
with tab_detail:
    st.subheader("Machine Time-Series Detail")

    # Machine selector — prioritise flagged
    flagged_ids = summary_df[summary_df["risk_tier"] != "normal"]["unit_id"].tolist()
    all_ids     = summary_df["unit_id"].tolist()
    ordered_ids = flagged_ids + [m for m in all_ids if m not in flagged_ids]

    selected_machine = st.selectbox(
        "Select Machine",
        options=ordered_ids,
        format_func=lambda x: (
            f"{TIER_ICONS[summary_df[summary_df['unit_id']==x]['risk_tier'].values[0]]} "
            f"{x} — {summary_df[summary_df['unit_id']==x]['risk_tier'].values[0].upper()}"
        ),
    )

    machine_ts   = ts_df[ts_df["unit_id"] == selected_machine].sort_values("date")
    machine_meta = summary_df[summary_df["unit_id"] == selected_machine].iloc[0]

    # Machine metadata header
    tier  = machine_meta["risk_tier"]
    color = TIER_COLORS[tier]
    st.markdown(
        f"""<div style='background:#1e2d3d; border:1px solid {color};
            border-radius:10px; padding:16px; margin-bottom:16px'>
            <span style='font-size:18px; font-weight:700; color:{color}'>
                {TIER_ICONS[tier]} {selected_machine}</span>
            &nbsp;&nbsp;
            <span style='color:#aaa'>
                {machine_meta['co2_type']} &nbsp;|&nbsp;
                {machine_meta['failure_mode']} &nbsp;|&nbsp;
                {machine_meta['anomaly_days']} anomaly days
            </span>
        </div>""",
        unsafe_allow_html=True,
    )

    # Anomaly overlay helper
    anomaly_dates = machine_ts[machine_ts["anomaly"] == 1]["date"]
    
    # Three sensor charts
    sensors = [
        ("mean_chiller",    "Chiller Temperature (°F)", "#E63946"),
        ("mean_buffer tank", "Buffer Pressure (psi)",    "#F4A261"),
        ("water_ml_dispensed",        "Water Dispensed (mL)",     "#2A9D8F"),
    ]

    for col_name, label, line_color in sensors:
        fig = go.Figure()

        # Anomaly shading
        for ad in anomaly_dates:
            fig.add_vrect(
                x0=ad - pd.Timedelta(hours=12),
                x1=ad + pd.Timedelta(hours=12),
                fillcolor="rgba(230,57,70,0.15)",
                line_width=0,
            )

        fig.add_trace(go.Scatter(
            x=machine_ts["date"],
            y=machine_ts[col_name],
            mode="lines+markers",
            line=dict(color=line_color, width=2),
            marker=dict(
                size=machine_ts["anomaly"].apply(lambda a: 10 if a else 5),
                color=machine_ts["anomaly"].apply(
                    lambda a: "#E63946" if a else line_color
                ),
                symbol=machine_ts["anomaly"].apply(
                    lambda a: "x" if a else "circle"
                ),
                line=dict(width=1, color="#fff"),
            ),
            name=label,
            hovertemplate=f"<b>{label}</b><br>%{{x|%b %d}}: %{{y:.1f}}<extra></extra>",
        ))

        fig.update_layout(
            title=dict(text=label, font=dict(size=14)),
            height=220,
            margin=dict(t=35, b=20, l=40, r=20),
            showlegend=False,
            xaxis=dict(showgrid=False),
            yaxis=dict(gridcolor="rgba(255,255,255,0.07)"),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)

    # Anomaly score timeline
    st.markdown("**Anomaly Score Over Time**")
    fig_score = go.Figure()
    fig_score.add_trace(go.Bar(
        x=machine_ts["date"],
        y=machine_ts["anomaly_score"],
        marker_color=machine_ts["anomaly"].apply(
            lambda a: TIER_COLORS[tier] if a else "#457B9D"
        ),
        name="Score",
        hovertemplate="%{x|%b %d}: %{y:.3f}<extra></extra>",
    ))
    fig_score.update_layout(
        height=180,
        margin=dict(t=10, b=20, l=40, r=20),
        showlegend=False,
        xaxis=dict(showgrid=False),
        yaxis=dict(gridcolor="rgba(255,255,255,0.07)", range=[0, 1]),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_score, use_container_width=True)
