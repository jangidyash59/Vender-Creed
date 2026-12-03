"""
=============================================================================
Venture Creed — Customer KPI Dashboard
=============================================================================
An interactive Streamlit dashboard tracking:
  1. Customer distribution by segment
  2. High-value customer percentage
  3. Revenue / Profit segment distribution
  4. High-growth potential accounts

Reuses the same clustering pipeline from venture_creed_clustering.py.

Author : Yash Jangid
Run    : streamlit run customer_kpi_dashboard.py
=============================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Venture Creed · Customer KPI Dashboard",
    page_icon="🎰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Constants ─────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
MISSING_MARKERS = {"None", "-", "", "nan", "NaN"}

ORDINAL_MAPS = {
    "Seasonality_Segment"     : {"Unknown": 1, "Non Seasonal": 0, "Potentially Seasonal": 2, "Highly Seasonal": 3},
    "EA_Segment"              : {"Unknown": 1, "Late Adopter": 0, "Trend Follower": 2, "Early Adopter": 3},
    "Revenue_Bucket"          : {"Unknown": 1, "L": 0, "M": 2, "H": 3},
    "Profit_Bucket"           : {"Unknown": 1, "L": 0, "M": 2, "H": 3},
    "Market_Share_Segment"    : {"Unknown": 1, "L": 0, "M": 2, "H": 3},
    "Casino_Size_Segment"     : {"Unknown": 1, "L": 0, "M": 2, "H": 3},
    "Market_Potential_Segment": {"Unknown": 1, "L": 0, "M": 2, "H": 3, "VH": 4},
    "Churn_Segment"           : {"Unknown": 1, "Minimal Change": 0, "Encouraging": 2, "Concerning": 3},
    "Competitiveness_Flag"    : {"Unknown": 0, "Yes": 1},
    "Volume_Segment"          : {"Unknown": 1, "Low": 0, "Medium": 2, "High": 3},
    "Density_Segment"         : {"Unknown": 1, "Low": 0, "Medium": 2, "High": 3},
    "Propensity"              : {"Unknown": 1, "L": 0, "M": 2, "H": 3},
}

LABEL_MAPS = {
    "Revenue_Bucket"          : {"L": "Low", "M": "Medium", "H": "High"},
    "Profit_Bucket"           : {"L": "Low", "M": "Medium", "H": "High"},
    "Market_Share_Segment"    : {"L": "Low", "M": "Medium", "H": "High"},
    "Casino_Size_Segment"     : {"L": "Low", "M": "Medium", "H": "High"},
    "Market_Potential_Segment": {"L": "Low", "M": "Medium", "H": "High", "VH": "Very High"},
    "Propensity"              : {"L": "Low", "M": "Medium", "H": "High"},
}

CLUSTER_NAMES = {
    0: "Standard / Low-Engagement Base",
    1: "High-Volume Competitive Accounts",
    2: "Lean High-Margin Accounts",
    3: "High-Growth Potential Early Adopters",
}

CLUSTER_COLORS = {
    0: "#636EFA",   # blue
    1: "#EF553B",   # red
    2: "#00CC96",   # green
    3: "#AB63FA",   # purple
}

CLUSTER_STRATEGIES = {
    0: "Re-engagement campaigns; entry-level lease promotions; educational webinars to increase adoption.",
    1: "Competitive retention: loyalty discounts, dedicated account managers, custom SLA packages.",
    2: "'Benefits Bonanza' loyalty programme; premium machine upgrades; upsell higher-class machines.",
    3: "Increased marketing spend; pilot new machines first; flexible lease incentives for trial & growth.",
}


# ─── Data Loading & Pipeline ──────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading and clustering data …")
def load_and_cluster():
    """Full preprocessing + clustering pipeline. Returns enriched DataFrame."""
    df = pd.read_feather("Clustering_Data.ftr")

    geo_cols = ["Street", "City", "State_Code", "Postal_Code", "Country"]
    id_col = "Customer_ID"
    behavioral_cols = [c for c in df.columns if c not in [id_col] + geo_cols]

    # Normalize missing
    df_clean = df.copy()
    for col in df_clean.columns:
        if pd.api.types.is_object_dtype(df_clean[col]) or pd.api.types.is_string_dtype(df_clean[col]):
            s = df_clean[col].astype(str).str.strip()
            df_clean[col] = s.where(~s.isin(MISSING_MARKERS), other=np.nan)

    # Readable labels
    df_labels = df_clean[behavioral_cols].copy()
    for col in behavioral_cols:
        df_labels[col] = df_labels[col].fillna("Unknown")
    for col, lmap in LABEL_MAPS.items():
        if col in df_labels.columns:
            df_labels[col] = df_labels[col].map(lmap).fillna(df_labels[col])

    # Encode
    df_model = df_clean[behavioral_cols].fillna("Unknown").copy()
    df_encoded = df_model.copy()
    for col, mapping in ORDINAL_MAPS.items():
        if col in df_encoded.columns:
            df_encoded[col] = df_encoded[col].map(mapping)
            df_encoded[col] = df_encoded[col].fillna(df_encoded[col].median())

    X = df_encoded.values.astype(float)

    # K-Means
    km = KMeans(n_clusters=4, random_state=RANDOM_STATE, n_init=20)
    cluster_labels = km.fit_predict(X)

    # PCA
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X)

    # Isolation Forest
    iso = IsolationForest(contamination=0.03, random_state=RANDOM_STATE, n_estimators=200)
    outlier_flags = iso.fit_predict(X)

    # Assemble
    result = pd.DataFrame()
    result["Customer_ID"] = df[id_col].values
    result["Cluster_ID"] = cluster_labels
    result["Cluster_Name"] = [CLUSTER_NAMES[c] for c in cluster_labels]
    result["Is_Outlier"] = (outlier_flags == -1).astype(int)
    result["PC1"] = X_pca[:, 0].round(4)
    result["PC2"] = X_pca[:, 1].round(4)

    for col in df_encoded.columns:
        result[f"{col}_Score"] = df_encoded[col].round(2).values

    for col in behavioral_cols:
        result[col] = df_labels[col].values

    # Geo columns
    for col in geo_cols:
        if col in df_clean.columns:
            result[col] = df_clean[col].values

    return result, behavioral_cols


# ─── Load Data ─────────────────────────────────────────────────────────────────
data, behavioral_cols = load_and_cluster()
total_customers = len(data)


# ─── Helper Functions ──────────────────────────────────────────────────────────
def kpi_card(label, value, delta=None, delta_color="normal"):
    """Display a metric."""
    st.metric(label=label, value=value, delta=delta, delta_color=delta_color)


def pct(n, total):
    return round(n / total * 100, 1)


# ─── Sidebar Filters ──────────────────────────────────────────────────────────
st.sidebar.markdown("## 🎛️ Filters")

selected_clusters = st.sidebar.multiselect(
    "Cluster",
    options=sorted(data["Cluster_Name"].unique()),
    default=sorted(data["Cluster_Name"].unique()),
)

revenue_opts = sorted(data["Revenue_Bucket"].unique())
selected_revenue = st.sidebar.multiselect(
    "Revenue Bucket",
    options=revenue_opts,
    default=revenue_opts,
)

profit_opts = sorted(data["Profit_Bucket"].unique())
selected_profit = st.sidebar.multiselect(
    "Profit Bucket",
    options=profit_opts,
    default=profit_opts,
)

show_outliers = st.sidebar.checkbox("Include outliers", value=True)

# Apply filters
mask = (
    data["Cluster_Name"].isin(selected_clusters)
    & data["Revenue_Bucket"].isin(selected_revenue)
    & data["Profit_Bucket"].isin(selected_profit)
)
if not show_outliers:
    mask = mask & (data["Is_Outlier"] == 0)

df = data[mask].copy()
filtered_count = len(df)


# =============================================================================
# HEADER
# =============================================================================
st.markdown(
    """
    <div style="text-align:center; padding: 0.5rem 0 1.5rem 0;">
        <h1 style="margin-bottom: 0;">🎰 Venture Creed — Customer KPI Dashboard</h1>
        <p style="color: #888; font-size: 1.05rem; margin-top: 0.3rem;">
            Casino Gaming Machine Customer Segmentation · 3,030 B2B Accounts · K-Means (K=4)
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if filtered_count < total_customers:
    st.info(
        f"Showing **{filtered_count:,}** of {total_customers:,} customers based on sidebar filters.",
        icon="🔍",
    )


# =============================================================================
# SECTION 1 — TOP-LINE KPIs
# =============================================================================
st.markdown("---")
st.markdown("### 📊 Top-Line KPIs")

# Compute KPI values
high_value_mask = (
    (df["Revenue_Bucket"] == "High") | (df["Profit_Bucket"] == "High")
)
n_high_value = high_value_mask.sum()

high_growth_mask = (
    (df["Cluster_Name"] == CLUSTER_NAMES[3])  # Early adopter cluster
)
n_high_growth = high_growth_mask.sum()

high_revenue_mask = df["Revenue_Bucket"] == "High"
n_high_revenue = high_revenue_mask.sum()

high_profit_mask = df["Profit_Bucket"] == "High"
n_high_profit = high_profit_mask.sum()

n_competitive = (df["Competitiveness_Flag"] == "Yes").sum()
n_outliers = df["Is_Outlier"].sum()

churn_risk_mask = df["Churn_Segment"] == "Concerning"
n_churn_risk = churn_risk_mask.sum()

k1, k2, k3, k4, k5, k6 = st.columns(6)
with k1:
    kpi_card("Total Customers", f"{filtered_count:,}")
with k2:
    kpi_card("High-Value Customers", f"{n_high_value:,}", f"{pct(n_high_value, filtered_count)}%")
with k3:
    kpi_card("High-Growth Potential", f"{n_high_growth:,}", f"{pct(n_high_growth, filtered_count)}%")
with k4:
    kpi_card("Competitive Accounts", f"{n_competitive:,}", f"{pct(n_competitive, filtered_count)}%")
with k5:
    kpi_card("Churn Risk", f"{n_churn_risk:,}", f"{pct(n_churn_risk, filtered_count)}%", delta_color="inverse")
with k6:
    kpi_card("Flagged Outliers", f"{n_outliers:,}", f"{pct(n_outliers, filtered_count)}%")


# =============================================================================
# SECTION 2 — CUSTOMER DISTRIBUTION BY SEGMENT
# =============================================================================
st.markdown("---")
st.markdown("### 🧩 Customer Distribution by Segment")

col_dist1, col_dist2 = st.columns([3, 2])

with col_dist1:
    cluster_counts = (
        df.groupby("Cluster_Name")
        .size()
        .reset_index(name="Count")
        .sort_values("Count", ascending=True)
    )
    cluster_counts["Percentage"] = (cluster_counts["Count"] / filtered_count * 100).round(1)
    cluster_counts["Color"] = cluster_counts["Cluster_Name"].map(
        {v: CLUSTER_COLORS[k] for k, v in CLUSTER_NAMES.items()}
    )

    fig_bar = px.bar(
        cluster_counts,
        y="Cluster_Name",
        x="Count",
        orientation="h",
        color="Cluster_Name",
        color_discrete_map={v: CLUSTER_COLORS[k] for k, v in CLUSTER_NAMES.items()},
        text=cluster_counts.apply(lambda r: f"{r['Count']:,}  ({r['Percentage']}%)", axis=1),
        labels={"Cluster_Name": "", "Count": "Number of Customers"},
    )
    fig_bar.update_traces(textposition="outside")
    fig_bar.update_layout(
        showlegend=False,
        height=350,
        margin=dict(l=20, r=80, t=30, b=30),
        xaxis_title="Customers",
        yaxis_title="",
    )
    st.plotly_chart(fig_bar, use_container_width=True)

with col_dist2:
    fig_pie = px.pie(
        cluster_counts,
        values="Count",
        names="Cluster_Name",
        color="Cluster_Name",
        color_discrete_map={v: CLUSTER_COLORS[k] for k, v in CLUSTER_NAMES.items()},
        hole=0.45,
    )
    fig_pie.update_traces(textinfo="percent+label", textposition="outside")
    fig_pie.update_layout(
        showlegend=False,
        height=350,
        margin=dict(l=10, r=10, t=30, b=30),
    )
    st.plotly_chart(fig_pie, use_container_width=True)


# =============================================================================
# SECTION 3 — HIGH-VALUE CUSTOMER PERCENTAGE
# =============================================================================
st.markdown("---")
st.markdown("### 💎 High-Value Customer Analysis")

col_hv1, col_hv2, col_hv3 = st.columns(3)

with col_hv1:
    st.markdown("#### Revenue Bucket Distribution")
    rev_dist = df["Revenue_Bucket"].value_counts().reset_index()
    rev_dist.columns = ["Revenue Bucket", "Count"]
    rev_dist["Percentage"] = (rev_dist["Count"] / filtered_count * 100).round(1)

    rev_colors = {"High": "#00CC96", "Medium": "#FFA15A", "Low": "#EF553B", "Unknown": "#B6B6B6"}
    fig_rev = px.bar(
        rev_dist,
        x="Revenue Bucket",
        y="Count",
        color="Revenue Bucket",
        color_discrete_map=rev_colors,
        text=rev_dist.apply(lambda r: f"{r['Count']}\n({r['Percentage']}%)", axis=1),
    )
    fig_rev.update_traces(textposition="outside")
    fig_rev.update_layout(showlegend=False, height=320, margin=dict(t=20, b=30))
    st.plotly_chart(fig_rev, use_container_width=True)

with col_hv2:
    st.markdown("#### Profit Bucket Distribution")
    prof_dist = df["Profit_Bucket"].value_counts().reset_index()
    prof_dist.columns = ["Profit Bucket", "Count"]
    prof_dist["Percentage"] = (prof_dist["Count"] / filtered_count * 100).round(1)

    prof_colors = {"High": "#00CC96", "Medium": "#FFA15A", "Low": "#EF553B", "Unknown": "#B6B6B6"}
    fig_prof = px.bar(
        prof_dist,
        x="Profit Bucket",
        y="Count",
        color="Profit Bucket",
        color_discrete_map=prof_colors,
        text=prof_dist.apply(lambda r: f"{r['Count']}\n({r['Percentage']}%)", axis=1),
    )
    fig_prof.update_traces(textposition="outside")
    fig_prof.update_layout(showlegend=False, height=320, margin=dict(t=20, b=30))
    st.plotly_chart(fig_prof, use_container_width=True)

with col_hv3:
    st.markdown("#### High-Value by Cluster")
    hv_by_cluster = (
        df[high_value_mask]
        .groupby("Cluster_Name")
        .size()
        .reset_index(name="High-Value Count")
    )
    total_by_cluster = df.groupby("Cluster_Name").size().reset_index(name="Total")
    hv_merged = hv_by_cluster.merge(total_by_cluster, on="Cluster_Name")
    hv_merged["High-Value %"] = (hv_merged["High-Value Count"] / hv_merged["Total"] * 100).round(1)

    fig_hv = px.bar(
        hv_merged,
        x="Cluster_Name",
        y="High-Value %",
        color="Cluster_Name",
        color_discrete_map={v: CLUSTER_COLORS[k] for k, v in CLUSTER_NAMES.items()},
        text=hv_merged.apply(lambda r: f"{r['High-Value %']}%\n({int(r['High-Value Count'])})", axis=1),
        labels={"Cluster_Name": "", "High-Value %": "% High-Value"},
    )
    fig_hv.update_traces(textposition="outside")
    fig_hv.update_layout(showlegend=False, height=320, margin=dict(t=20, b=30))
    st.plotly_chart(fig_hv, use_container_width=True)


# =============================================================================
# SECTION 4 — REVENUE / PROFIT SEGMENT DISTRIBUTION
# =============================================================================
st.markdown("---")
st.markdown("### 📈 Revenue & Profit Segment Distribution by Cluster")

col_rp1, col_rp2 = st.columns(2)

with col_rp1:
    rev_cross = pd.crosstab(df["Cluster_Name"], df["Revenue_Bucket"])
    # Normalize to percentages within each cluster
    rev_cross_pct = rev_cross.div(rev_cross.sum(axis=1), axis=0) * 100

    # Order columns
    col_order = [c for c in ["Low", "Unknown", "Medium", "High"] if c in rev_cross_pct.columns]
    rev_cross_pct = rev_cross_pct[col_order]

    fig_rev_stack = px.bar(
        rev_cross_pct.reset_index().melt(id_vars="Cluster_Name", var_name="Revenue", value_name="Pct"),
        x="Cluster_Name",
        y="Pct",
        color="Revenue",
        color_discrete_map={"High": "#00CC96", "Medium": "#FFA15A", "Low": "#EF553B", "Unknown": "#B6B6B6"},
        text="Pct",
        barmode="stack",
        labels={"Cluster_Name": "", "Pct": "% of Cluster"},
        title="Revenue Bucket Composition per Cluster",
    )
    fig_rev_stack.update_traces(texttemplate="%{text:.0f}%", textposition="inside")
    fig_rev_stack.update_layout(height=400, margin=dict(t=40, b=30))
    st.plotly_chart(fig_rev_stack, use_container_width=True)

with col_rp2:
    prof_cross = pd.crosstab(df["Cluster_Name"], df["Profit_Bucket"])
    prof_cross_pct = prof_cross.div(prof_cross.sum(axis=1), axis=0) * 100

    col_order_p = [c for c in ["Low", "Unknown", "Medium", "High"] if c in prof_cross_pct.columns]
    prof_cross_pct = prof_cross_pct[col_order_p]

    fig_prof_stack = px.bar(
        prof_cross_pct.reset_index().melt(id_vars="Cluster_Name", var_name="Profit", value_name="Pct"),
        x="Cluster_Name",
        y="Pct",
        color="Profit",
        color_discrete_map={"High": "#00CC96", "Medium": "#FFA15A", "Low": "#EF553B", "Unknown": "#B6B6B6"},
        text="Pct",
        barmode="stack",
        labels={"Cluster_Name": "", "Pct": "% of Cluster"},
        title="Profit Bucket Composition per Cluster",
    )
    fig_prof_stack.update_traces(texttemplate="%{text:.0f}%", textposition="inside")
    fig_prof_stack.update_layout(height=400, margin=dict(t=40, b=30))
    st.plotly_chart(fig_prof_stack, use_container_width=True)


# =============================================================================
# SECTION 5 — HIGH-GROWTH POTENTIAL ACCOUNTS
# =============================================================================
st.markdown("---")
st.markdown("### 🚀 High-Growth Potential Accounts")

col_g1, col_g2 = st.columns([3, 2])

with col_g1:
    # Market Potential × EA Segment heatmap-style view
    growth_indicators = df[["Market_Potential_Segment", "EA_Segment", "Cluster_Name"]].copy()
    growth_cross = pd.crosstab(
        growth_indicators["Market_Potential_Segment"],
        growth_indicators["EA_Segment"],
    )

    # Reorder
    mp_order = [v for v in ["Low", "Unknown", "Medium", "High", "Very High"] if v in growth_cross.index]
    ea_order = [v for v in ["Late Adopter", "Unknown", "Trend Follower", "Early Adopter"] if v in growth_cross.columns]
    growth_cross = growth_cross.reindex(index=mp_order, columns=ea_order, fill_value=0)

    fig_heat = px.imshow(
        growth_cross.values,
        x=growth_cross.columns.tolist(),
        y=growth_cross.index.tolist(),
        color_continuous_scale="YlOrRd",
        text_auto=True,
        labels=dict(x="Early Adopter Segment", y="Market Potential", color="Customers"),
        aspect="auto",
    )
    fig_heat.update_layout(
        title="Market Potential × Early Adopter Matrix",
        height=380,
        margin=dict(t=40, b=30),
    )
    st.plotly_chart(fig_heat, use_container_width=True)

with col_g2:
    st.markdown("#### Growth Indicators Summary")

    # High Market Potential
    high_mp = df["Market_Potential_Segment"].isin(["High", "Very High"]).sum()
    # Early Adopters
    early_adopters = (df["EA_Segment"] == "Early Adopter").sum()
    # Encouraging churn (positive)
    encouraging = (df["Churn_Segment"] == "Encouraging").sum()
    # Both high MP + EA
    dual_growth = (
        df["Market_Potential_Segment"].isin(["High", "Very High"])
        & (df["EA_Segment"].isin(["Early Adopter", "Trend Follower"]))
    ).sum()

    gm1, gm2 = st.columns(2)
    with gm1:
        kpi_card("High Market Potential", f"{high_mp:,}", f"{pct(high_mp, filtered_count)}%")
    with gm2:
        kpi_card("Early Adopters", f"{early_adopters:,}", f"{pct(early_adopters, filtered_count)}%")

    gm3, gm4 = st.columns(2)
    with gm3:
        kpi_card("Encouraging Churn", f"{encouraging:,}", f"{pct(encouraging, filtered_count)}%")
    with gm4:
        kpi_card("Dual Growth Signal", f"{dual_growth:,}", f"{pct(dual_growth, filtered_count)}%")

    st.caption(
        "**Dual Growth Signal**: Customers with High/Very High Market Potential "
        "who are also Early Adopters or Trend Followers — prime targets for pilot programmes."
    )


# =============================================================================
# SECTION 6 — CLUSTER PROFILE RADAR
# =============================================================================
st.markdown("---")
st.markdown("### 🎯 Cluster Behavioral Profiles")

score_cols = [c for c in df.columns if c.endswith("_Score")]
score_labels = [c.replace("_Score", "") for c in score_cols]

profile = df.groupby("Cluster_Name")[score_cols].mean()

fig_radar = go.Figure()
for cid, cname in CLUSTER_NAMES.items():
    if cname not in profile.index:
        continue
    vals = profile.loc[cname].values.tolist()
    vals += vals[:1]  # close the polygon
    theta = score_labels + [score_labels[0]]

    fig_radar.add_trace(go.Scatterpolar(
        r=vals,
        theta=theta,
        fill="toself",
        name=cname,
        line_color=CLUSTER_COLORS[cid],
        opacity=0.7,
    ))

fig_radar.update_layout(
    polar=dict(
        radialaxis=dict(visible=True, range=[0, profile.values.max() * 1.15]),
    ),
    title="Cluster Feature Radar — Mean Encoded Scores",
    height=500,
    margin=dict(t=60, b=40),
)
st.plotly_chart(fig_radar, use_container_width=True)


# =============================================================================
# SECTION 7 — CLUSTER PCA SCATTER
# =============================================================================
st.markdown("---")
st.markdown("### 🗺️ Cluster Landscape (PCA 2D Projection)")

fig_pca = px.scatter(
    df,
    x="PC1",
    y="PC2",
    color="Cluster_Name",
    color_discrete_map={v: CLUSTER_COLORS[k] for k, v in CLUSTER_NAMES.items()},
    symbol=df["Is_Outlier"].map({0: "Normal", 1: "Outlier"}),
    hover_data=["Customer_ID", "Revenue_Bucket", "Profit_Bucket", "Market_Potential_Segment"],
    opacity=0.6,
    labels={"PC1": "Principal Component 1", "PC2": "Principal Component 2", "Cluster_Name": "Cluster"},
)
fig_pca.update_layout(
    height=500,
    margin=dict(t=20, b=40),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
)
st.plotly_chart(fig_pca, use_container_width=True)


# =============================================================================
# SECTION 8 — CLUSTER STRATEGY CARDS
# =============================================================================
st.markdown("---")
st.markdown("### 📋 Segment Strategy Cards")

for cid in sorted(CLUSTER_NAMES.keys()):
    cname = CLUSTER_NAMES[cid]
    subset = df[df["Cluster_Name"] == cname]
    if len(subset) == 0:
        continue

    n = len(subset)
    share = pct(n, filtered_count)
    hv = ((subset["Revenue_Bucket"] == "High") | (subset["Profit_Bucket"] == "High")).sum()
    hv_pct = pct(hv, n) if n > 0 else 0

    color = CLUSTER_COLORS[cid]
    with st.container():
        st.markdown(
            f"""
            <div style="border-left: 5px solid {color}; padding: 0.8rem 1.2rem; margin-bottom: 1rem;
                        background: rgba({int(color[1:3],16)},{int(color[3:5],16)},{int(color[5:7],16)},0.08);
                        border-radius: 0 8px 8px 0;">
                <h4 style="margin:0; color:{color};">Cluster {cid}: {cname}</h4>
                <p style="margin:0.3rem 0 0 0;">
                    <b>{n:,}</b> customers ({share}%) &nbsp;·&nbsp;
                    <b>{hv:,}</b> high-value ({hv_pct}%) &nbsp;·&nbsp;
                    <b>{subset['Is_Outlier'].sum()}</b> outliers
                </p>
                <p style="margin:0.4rem 0 0 0; font-style:italic;">
                    💡 {CLUSTER_STRATEGIES[cid]}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =============================================================================
# SECTION 9 — DETAILED DATA TABLE
# =============================================================================
st.markdown("---")
with st.expander("📄 View Detailed Customer Data", expanded=False):
    display_cols = [
        "Customer_ID", "Cluster_Name", "Revenue_Bucket", "Profit_Bucket",
        "Market_Potential_Segment", "EA_Segment", "Casino_Size_Segment",
        "Volume_Segment", "Churn_Segment", "Competitiveness_Flag", "Is_Outlier",
    ]
    available_cols = [c for c in display_cols if c in df.columns]
    st.dataframe(
        df[available_cols],
        use_container_width=True,
        height=400,
    )

# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "Dashboard built on Venture Creed clustering pipeline · "
    "K-Means (K=4) · Silhouette 0.40 · CH 1,106 · ARI 0.98–1.00 · "
    "Data: 3,030 B2B casino gaming accounts"
)
