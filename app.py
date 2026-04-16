"""
Store-Item Sales Forecasting Dashboard
=======================================
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pickle, os, sys
sys.path.insert(0, os.path.dirname(__file__))

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Store-Item Sales Forecasting",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  [data-testid="stAppViewContainer"] { background: #f4f6fb; }
  .kpi-card {
    background: white; border-radius: 14px; padding: 18px 16px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.07);
    text-align: center; border-top: 4px solid #6C3FC5;
  }
  .kpi-card h2 { font-size: 30px; color: #6C3FC5; margin: 0 0 4px 0; }
  .kpi-card p  { font-size: 12px; color: #777; margin: 0; }
  .section-title {
    font-size: 17px; font-weight: 700; color: #1a3a6b;
    border-left: 4px solid #6C3FC5; padding-left: 10px; margin-bottom: 8px;
  }
  .badge {
    display:inline-block; background:#6C3FC5; color:white;
    border-radius:20px; padding:3px 12px; font-size:12px; font-weight:600;
  }
</style>
""", unsafe_allow_html=True)

# ── Data Loaders ──────────────────────────────────────────────────────────────
DATA_DIR   = os.path.dirname(__file__)
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
PRED_PATH  = os.path.join(DATA_DIR, "predictions.csv")
MODEL_PATH = os.path.join(DATA_DIR, "lgbm_model.pkl")

@st.cache_data
def load_train():
    df = pd.read_csv(TRAIN_PATH, parse_dates=["date"])
    df["year"]  = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["dow"]   = df["date"].dt.dayofweek
    df["week"]  = df["date"].dt.isocalendar().week.astype(int)
    df["quarter"] = df["date"].dt.quarter
    return df

@st.cache_data
def load_predictions():
    return pd.read_csv(PRED_PATH, parse_dates=["date"])

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    return None

train  = load_train()
preds  = load_predictions()
bundle = load_model()
metrics = bundle["metrics"] if bundle else {"MAE": "–", "RMSE": "–", "SMAPE": "–"}

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛒 Sales Forecasting")
    st.markdown("**Dataset:** 5-Year Store-Item Sales  \n**Stores:** 10 &nbsp;|&nbsp; **Items:** 50")
    st.markdown("---")

    stores  = sorted(train["store"].unique())
    items   = sorted(train["item"].unique())
    sel_store = st.selectbox("🏪 Store", stores, index=0)
    sel_item  = st.selectbox("📦 Item",  items,  index=0)

    st.markdown("---")
    st.markdown("### 📅 History Range")
    year_range = st.slider("Year Filter", 2013, 2017, (2013, 2017))

    st.markdown("---")
    st.markdown("### 🔢 Aggregation")
    agg_freq = st.radio("View by", ["Daily", "Weekly", "Monthly"], index=2)

    st.markdown("---")
    st.markdown(f"""
    **Model:** LightGBM  
    **Features:** 38  
    **Val MAE:** `{metrics['MAE']}`  
    **Val RMSE:** `{metrics['RMSE']}`  
    **Val SMAPE:** `{metrics['SMAPE']}%`
    """)

# ── Filtered Data ─────────────────────────────────────────────────────────────
train_sel = train[
    (train["store"] == sel_store) &
    (train["item"]  == sel_item)  &
    (train["year"]  >= year_range[0]) &
    (train["year"]  <= year_range[1])
]
preds_sel = preds[
    (preds["store"] == sel_store) &
    (preds["item"]  == sel_item)
]

freq_map = {"Daily": "D", "Weekly": "W", "Monthly": "ME"}
freq = freq_map[agg_freq]

hist_agg = train_sel.set_index("date")["sales"].resample(freq).sum().reset_index()
pred_agg = preds_sel.set_index("date")["predicted_sales"].resample(freq).sum().reset_index()

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div style='background:linear-gradient(135deg,#6C3FC5 0%,#1a3a6b 100%);
     padding:22px 30px;border-radius:16px;margin-bottom:20px;'>
  <h1 style='color:white;margin:0;font-size:26px;'>
    🛒 Store-Item Sales Forecasting Dashboard
  </h1>
  <p style='color:#ccc;margin:5px 0 0;'>
    Store <b style="color:white">{sel_store}</b> &nbsp;·&nbsp;
    Item <b style="color:white">{sel_item}</b> &nbsp;·&nbsp;
    LightGBM · 38 Features · SMAPE {metrics['SMAPE']}%
  </p>
</div>
""", unsafe_allow_html=True)

# ── KPI Cards ─────────────────────────────────────────────────────────────────
total_hist   = int(train_sel["sales"].sum())
avg_daily    = round(train_sel["sales"].mean(), 1)
peak_day     = int(train_sel["sales"].max())
total_fore   = int(preds_sel["predicted_sales"].sum())
yoy_growth   = round((train[train["year"]==2017]["sales"].mean() /
                      train[train["year"]==2013]["sales"].mean() - 1) * 100, 1)

c1,c2,c3,c4,c5 = st.columns(5)
for col, val, label, sub in [
    (c1, f"{total_hist:,}",   "📊 Total Historical", f"{year_range[0]}–{year_range[1]}"),
    (c2, f"{avg_daily}",      "📈 Avg Daily Sales",  "Units/day"),
    (c3, f"{peak_day}",       "🚀 Peak Single Day",  "Max units"),
    (c4, f"{total_fore:,}",   "🔮 3-Month Forecast", "Jan–Mar 2018"),
    (c5, f"+{yoy_growth}%",   "📉 4-Year Growth",    "2013→2017 trend"),
]:
    with col:
        st.markdown(f"""
        <div class='kpi-card'><h2>{val}</h2><p><b>{label}</b><br>{sub}</p></div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Row 1: Main Forecast Chart ────────────────────────────────────────────────
st.markdown("<div class='section-title'>📈 Historical Sales + 3-Month Forecast (Jan–Mar 2018)</div>",
            unsafe_allow_html=True)

fig_main = go.Figure()

# Historical
fig_main.add_trace(go.Scatter(
    x=hist_agg["date"], y=hist_agg["sales"],
    mode="lines", name="Historical Sales",
    line=dict(color="#6C3FC5", width=1.8),
    fill="tozeroy", fillcolor="rgba(108,63,197,0.07)"
))

# Forecast
fig_main.add_trace(go.Scatter(
    x=pred_agg["date"], y=pred_agg["predicted_sales"],
    mode="lines+markers", name="Forecast (2018)",
    line=dict(color="#F4802A", width=2.5, dash="dash"),
    marker=dict(size=6, color="#F4802A")
))

# Confidence band ±12%
fig_main.add_trace(go.Scatter(
    x=list(pred_agg["date"]) + list(pred_agg["date"])[::-1],
    y=list(pred_agg["predicted_sales"]*1.12) + list(pred_agg["predicted_sales"]*0.88)[::-1],
    fill="toself", fillcolor="rgba(244,128,42,0.10)",
    line=dict(color="rgba(0,0,0,0)"),
    name="±12% Confidence Band"
))

# Vertical separator
fig_main.add_vline(
    x=pd.Timestamp("2018-01-01"),
    line_dash="dot",
    line_color="#888"
)

# 2. Add annotation separately
fig_main.add_annotation(
    x=pd.Timestamp("2018-01-01"),
    y=max(hist_agg["sales"]),
    text="Forecast Starts",
    showarrow=True,
    arrowhead=2,
    yshift=10
)

fig_main.update_layout(
    height=380, margin=dict(t=10,b=20,l=10,r=10),
    legend=dict(orientation="h", y=1.06),
    plot_bgcolor="white", paper_bgcolor="white",
    xaxis=dict(showgrid=True, gridcolor="#f0f0f0", title="Date"),
    yaxis=dict(showgrid=True, gridcolor="#f0f0f0", title="Sales (Units)"),
)
st.plotly_chart(fig_main, use_container_width=True)

# ── Row 2: Seasonality + DOW ──────────────────────────────────────────────────
col_a, col_b = st.columns(2)

with col_a:
    st.markdown("<div class='section-title'>🗓️ Monthly Seasonality (All Stores & Items)</div>",
                unsafe_allow_html=True)
    month_avg = train.groupby("month")["sales"].mean().reset_index()
    month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    month_avg["month_name"] = month_avg["month"].apply(lambda x: month_names[x-1])

    fig_month = px.bar(month_avg, x="month_name", y="sales",
                       color="sales", color_continuous_scale="Purples",
                       labels={"sales": "Avg Daily Sales", "month_name": "Month"},
                       text=month_avg["sales"].round(1))
    fig_month.update_traces(textposition="outside", textfont_size=10)
    fig_month.update_layout(height=310, margin=dict(t=10,b=10,l=10,r=10),
                             coloraxis_showscale=False,
                             plot_bgcolor="white", paper_bgcolor="white",
                             xaxis_title="", yaxis_title="Avg Daily Sales")
    st.plotly_chart(fig_month, use_container_width=True)

with col_b:
    st.markdown("<div class='section-title'>📆 Day-of-Week Pattern</div>", unsafe_allow_html=True)
    dow_labels = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    dow_avg = train.groupby("dow")["sales"].mean().reset_index()
    dow_avg["day"] = dow_avg["dow"].apply(lambda x: dow_labels[x])
    colors = ["#F4802A" if d in ["Sat","Sun"] else "#6C3FC5" for d in dow_avg["day"]]

    fig_dow = go.Figure(go.Bar(
        x=dow_avg["day"], y=dow_avg["sales"],
        marker_color=colors,
        text=dow_avg["sales"].round(1), textposition="outside"
    ))
    fig_dow.update_layout(height=310, margin=dict(t=10,b=10,l=10,r=10),
                           plot_bgcolor="white", paper_bgcolor="white",
                           xaxis_title="", yaxis_title="Avg Daily Sales",
                           yaxis=dict(showgrid=True, gridcolor="#f0f0f0"))
    st.plotly_chart(fig_dow, use_container_width=True)

# ── Row 3: Year-over-Year + Store Heatmap ─────────────────────────────────────
col_c, col_d = st.columns(2)

with col_c:
    st.markdown("<div class='section-title'>📊 Year-over-Year Sales Trend</div>", unsafe_allow_html=True)
    yoy = train.groupby(["year","month"])["sales"].mean().reset_index()
    yoy["month_name"] = yoy["month"].apply(lambda x: month_names[x-1])

    fig_yoy = px.line(yoy, x="month_name", y="sales", color="year",
                      color_discrete_sequence=px.colors.sequential.Purples[2:],
                      markers=True, labels={"sales":"Avg Sales","month_name":"Month","year":"Year"})
    fig_yoy.update_layout(height=310, margin=dict(t=10,b=10,l=10,r=10),
                           plot_bgcolor="white", paper_bgcolor="white",
                           legend=dict(orientation="h", y=1.08),
                           xaxis=dict(tickangle=-30),
                           yaxis=dict(showgrid=True, gridcolor="#f0f0f0"))
    st.plotly_chart(fig_yoy, use_container_width=True)

with col_d:
    st.markdown("<div class='section-title'>🌡️ Store × Month Sales Heatmap</div>", unsafe_allow_html=True)
    heat = train.groupby(["store","month"])["sales"].mean().unstack()
    heat.columns = [month_names[m-1] for m in heat.columns]

    fig_heat = px.imshow(heat, color_continuous_scale="Purples",
                         labels=dict(x="Month", y="Store", color="Avg Sales"),
                         aspect="auto",
                         text_auto=".0f")
    fig_heat.update_layout(height=310, margin=dict(t=10,b=10,l=10,r=10))
    st.plotly_chart(fig_heat, use_container_width=True)

# ── Row 4: Item Sales Distribution + Top/Bottom Items ─────────────────────────
col_e, col_f = st.columns(2)

with col_e:
    st.markdown("<div class='section-title'>📦 Top 10 Items by Total Sales</div>", unsafe_allow_html=True)
    item_totals = train.groupby("item")["sales"].sum().sort_values(ascending=True).tail(10).reset_index()
    fig_items = px.bar(item_totals, x="sales", y=item_totals["item"].astype(str),
                       orientation="h", color="sales",
                       color_continuous_scale="Purples",
                       labels={"sales":"Total Sales","item":"Item"},
                       text="sales")
    fig_items.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
    fig_items.update_layout(height=310, margin=dict(t=10,b=10,l=10,r=10),
                             coloraxis_showscale=False,
                             plot_bgcolor="white", paper_bgcolor="white",
                             xaxis=dict(showgrid=True, gridcolor="#f0f0f0"))
    st.plotly_chart(fig_items, use_container_width=True)

with col_f:
    st.markdown("<div class='section-title'>🏪 Store Sales Comparison (All Items)</div>", unsafe_allow_html=True)
    store_yr = train.groupby(["store","year"])["sales"].sum().reset_index()
    fig_store = px.bar(store_yr, x="store", y="sales", color="year",
                       barmode="group",
                       color_discrete_sequence=px.colors.sequential.Purples[1:],
                       labels={"sales":"Total Sales","store":"Store","year":"Year"})
    fig_store.update_layout(height=310, margin=dict(t=10,b=10,l=10,r=10),
                             plot_bgcolor="white", paper_bgcolor="white",
                             legend=dict(orientation="h", y=1.08, font=dict(size=10)),
                             xaxis=dict(tickmode="linear"),
                             yaxis=dict(showgrid=True, gridcolor="#f0f0f0"))
    st.plotly_chart(fig_store, use_container_width=True)

# ── Row 5: Forecast Deep Dive + Sales Distribution ────────────────────────────
col_g, col_h = st.columns(2)

with col_g:
    st.markdown("<div class='section-title'>🔮 Forecast: All Stores for Selected Item</div>",
                unsafe_allow_html=True)
    preds_item = preds[preds["item"] == sel_item]
    preds_item_monthly = preds_item.groupby(["store","date"])["predicted_sales"] \
                                   .sum().reset_index()
    preds_item_monthly = preds_item_monthly.set_index("date") \
                                           .groupby("store")["predicted_sales"] \
                                           .resample("W").sum().reset_index()
    fig_all_stores = px.line(preds_item_monthly, x="date", y="predicted_sales",
                              color="store", color_discrete_sequence=px.colors.qualitative.Vivid,
                              labels={"predicted_sales":"Forecast","store":"Store"},
                              markers=False)
    fig_all_stores.update_layout(height=310, margin=dict(t=10,b=10,l=10,r=10),
                                  plot_bgcolor="white", paper_bgcolor="white",
                                  legend=dict(orientation="h", y=1.08, font=dict(size=10)),
                                  yaxis=dict(showgrid=True, gridcolor="#f0f0f0"))
    st.plotly_chart(fig_all_stores, use_container_width=True)

with col_h:
    st.markdown("<div class='section-title'>📊 Sales Distribution by Store</div>",
                unsafe_allow_html=True)
    fig_box = px.box(train[train["item"] == sel_item],
                     x=train[train["item"] == sel_item]["store"].astype(str),
                     y="sales", color_discrete_sequence=["#6C3FC5"],
                     labels={"x":"Store","sales":"Daily Sales"})
    fig_box.update_layout(height=310, margin=dict(t=10,b=10,l=10,r=10),
                           plot_bgcolor="white", paper_bgcolor="white",
                           showlegend=False,
                           yaxis=dict(showgrid=True, gridcolor="#f0f0f0"))
    st.plotly_chart(fig_box, use_container_width=True)

# ── Row 6: Feature Importance + Forecast Table ────────────────────────────────
col_i, col_j = st.columns([1.2, 0.8])

with col_i:
    st.markdown("<div class='section-title'>🔍 Feature Importance (LightGBM)</div>",
                unsafe_allow_html=True)
    if bundle and hasattr(bundle["model"], "feature_importances_"):
        fi = pd.DataFrame({
            "Feature": bundle["avail_cols"],
            "Importance": bundle["model"].feature_importances_
        }).nlargest(15, "Importance").sort_values("Importance")

        fig_fi = px.bar(fi, x="Importance", y="Feature", orientation="h",
                        color="Importance", color_continuous_scale="Purples")
        fig_fi.update_layout(height=400, margin=dict(t=10,b=10,l=10,r=10),
                              coloraxis_showscale=False,
                              plot_bgcolor="white", paper_bgcolor="white",
                              xaxis=dict(showgrid=True, gridcolor="#f0f0f0"))
        st.plotly_chart(fig_fi, use_container_width=True)
    else:
        st.info("Model not loaded.")

with col_j:
    st.markdown("<div class='section-title'>📋 Forecast Table (Selected Store & Item)</div>",
                unsafe_allow_html=True)
    disp = preds_sel[["date","predicted_sales"]].copy()
    disp["date"] = disp["date"].dt.strftime("%Y-%m-%d")
    disp.columns = ["Date", "Forecast (Units)"]
    st.dataframe(disp, use_container_width=True, height=380, hide_index=True)
    total_3m = int(preds_sel["predicted_sales"].sum())
    st.success(f"**Total 3-Month Forecast:** {total_3m:,} units")

# ── Row 7: Quarterly Breakdown ─────────────────────────────────────────────────
st.markdown("<div class='section-title'>📅 3-Month Forecast Breakdown by Store × Item (Heatmap)</div>",
            unsafe_allow_html=True)
pivot = preds.groupby(["store","item"])["predicted_sales"].sum().unstack()
fig_pivot = px.imshow(pivot,
                      color_continuous_scale="YlOrRd",
                      labels=dict(x="Item", y="Store", color="Total Forecast"),
                      aspect="auto", text_auto=".0f")
fig_pivot.update_layout(height=350, margin=dict(t=10,b=10,l=10,r=10))
st.plotly_chart(fig_pivot, use_container_width=True)

# ── Model Report ──────────────────────────────────────────────────────────────
st.markdown("<div class='section-title'>📊 Model Performance Report</div>", unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4)
for col, label, val, note in [
    (m1, "MAE",   metrics["MAE"],   "Mean Absolute Error"),
    (m2, "RMSE",  metrics["RMSE"],  "Root Mean Squared Error"),
    (m3, "SMAPE", f"{metrics['SMAPE']}%", "Symmetric MAPE"),
    (m4, "Model", "LightGBM", "38 Features, 300 Trees"),
]:
    with col:
        st.markdown(f"""
        <div class='kpi-card'><h2>{val}</h2><p><b>{label}</b><br>{note}</p></div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<hr>
<div style='text-align:center;color:#999;font-size:12px;'>
  Store-Item Sales Forecasting · LightGBM · 38 Features · 500 Store-Item Combinations ·
  5-Year Training Data (2013–2017) · Forecast: Jan–Mar 2018
</div>
""", unsafe_allow_html=True)
