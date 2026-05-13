"""
Sales Dashboard with Predictions
=================================
An interactive sales analytics dashboard with ML-powered forecasting.
Uses linear regression and moving averages to predict future revenue.

Run with:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from datetime import datetime, timedelta
import io

st.set_page_config(
    page_title="Sales Dashboard",
    page_icon="📈",
    layout="wide",
)

# ── Sample datasets ────────────────────────────────────────────────────────────
DATASETS = {
    "Retail Store": {
        "months": ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
        "revenue": [42000, 38000, 45000, 51000, 48000, 55000,
                    62000, 59000, 67000, 71000, 78000, 85000],
        "units": [840, 760, 900, 1020, 960, 1100,
                  1240, 1180, 1340, 1420, 1560, 1700],
        "products": {
            "Electronics": 98000, "Clothing": 74000,
            "Food & Drink": 61000, "Home & Garden": 48000,
        },
        "regions": {"North": 112000, "South": 89000, "East": 74000, "West": 86000},
    },
    "SaaS Company": {
        "months": ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
        "revenue": [12000, 13500, 15200, 16800, 18400, 21000,
                    23500, 25800, 28200, 31000, 34500, 38000],
        "units": [120, 135, 152, 168, 184, 210,
                  235, 258, 282, 310, 345, 380],
        "products": {
            "Starter Plan": 52000, "Pro Plan": 98000, "Enterprise": 128000,
        },
        "regions": {"EMEA": 98000, "Americas": 134000, "APAC": 46000},
    },
    "E-commerce": {
        "months": ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
        "revenue": [95000, 72000, 81000, 88000, 102000, 115000,
                    98000, 121000, 134000, 156000, 198000, 245000],
        "units": [1900, 1440, 1620, 1760, 2040, 2300,
                  1960, 2420, 2680, 3120, 3960, 4900],
        "products": {
            "Electronics": 312000, "Fashion": 198000,
            "Sports": 145000, "Books": 67000, "Other": 89000,
        },
        "regions": {"UK": 198000, "US": 312000, "EU": 156000, "Other": 145000},
    },
}


# ── ML Forecasting ─────────────────────────────────────────────────────────────
def linear_regression_forecast(revenue: list, forecast_periods: int = 3) -> dict:
    """Fit a linear regression model and forecast future revenue."""
    X = np.arange(len(revenue)).reshape(-1, 1)
    y = np.array(revenue)

    model = LinearRegression()
    model.fit(X, y)

    y_pred = model.predict(X)
    mae = mean_absolute_error(y, y_pred)
    r2 = r2_score(y, y_pred)

    future_X = np.arange(len(revenue), len(revenue) + forecast_periods).reshape(-1, 1)
    forecast = model.predict(future_X).tolist()

    return {
        "forecast": [max(0, round(f)) for f in forecast],
        "slope": round(model.coef_[0]),
        "intercept": round(model.intercept_),
        "mae": round(mae),
        "r2": round(r2, 3),
        "fitted": [round(v) for v in y_pred.tolist()],
    }


def moving_average_forecast(revenue: list, window: int = 3, periods: int = 3) -> list:
    """Simple moving average forecast."""
    ma = sum(revenue[-window:]) / window
    return [round(ma)] * periods


def growth_rates(revenue: list) -> list:
    """Calculate month-over-month growth percentages."""
    return [
        round((revenue[i] - revenue[i - 1]) / revenue[i - 1] * 100, 1)
        for i in range(1, len(revenue))
    ]


# ── UI ─────────────────────────────────────────────────────────────────────────
st.title("📈 Sales Dashboard with Predictions")
st.markdown("Interactive sales analytics with **ML-powered revenue forecasting** using linear regression.")

# Sidebar controls
with st.sidebar:
    st.header("Settings")
    dataset_name = st.selectbox("Dataset", list(DATASETS.keys()))
    forecast_periods = st.slider("Forecast months", 1, 6, 3)
    show_ma = st.checkbox("Show moving average forecast", value=True)
    ma_window = st.slider("Moving average window", 2, 6, 3) if show_ma else 3
    st.divider()
    st.caption("Upload your own CSV below to analyse real data.")
    uploaded = st.file_uploader("Upload sales CSV", type=["csv"])

# Load data
if uploaded:
    try:
        df_upload = pd.read_csv(uploaded)
        st.sidebar.success(f"Loaded {len(df_upload)} rows")
        revenue_col = st.sidebar.selectbox("Revenue column", df_upload.select_dtypes(include=[np.number]).columns)
        month_col = st.sidebar.selectbox("Month/period column", df_upload.columns)
        months = df_upload[month_col].astype(str).tolist()
        revenue = df_upload[revenue_col].tolist()
        products = {}
        regions = {}
        units = revenue
    except Exception as e:
        st.error(f"Error reading file: {e}")
        uploaded = None

if not uploaded:
    ds = DATASETS[dataset_name]
    months = ds["months"]
    revenue = ds["revenue"]
    products = ds["products"]
    regions = ds["regions"]
    units = ds["units"]

# Run forecasts
lr = linear_regression_forecast(revenue, forecast_periods)
forecast_labels = [f"+{i+1}m" for i in range(forecast_periods)]
ma_forecast = moving_average_forecast(revenue, ma_window, forecast_periods) if show_ma else []
growth = growth_rates(revenue)

# ── Metric cards ───────────────────────────────────────────────────────────────
total = sum(revenue)
avg = round(total / len(revenue))
best_month = months[revenue.index(max(revenue))]
overall_growth = round((revenue[-1] - revenue[0]) / revenue[0] * 100, 1)

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Total revenue", f"${total:,.0f}")
m2.metric("Avg monthly", f"${avg:,.0f}")
m3.metric("Best month", best_month)
m4.metric("YTD growth", f"{'+' if overall_growth > 0 else ''}{overall_growth}%")
m5.metric("Model R²", f"{lr['r2']}")

st.divider()

# ── Revenue trend + forecast ───────────────────────────────────────────────────
st.subheader("Revenue trend & forecast")

all_labels = months + forecast_labels
actual_data = revenue + [None] * forecast_periods
lr_forecast_data = [None] * (len(months) - 1) + [revenue[-1]] + lr["forecast"]

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=all_labels, y=actual_data, name="Actual revenue",
    line=dict(color="#1D9E75", width=2.5),
    mode="lines+markers", marker=dict(size=6),
    fill="tozeroy", fillcolor="rgba(29,158,117,0.08)",
))
fig.add_trace(go.Scatter(
    x=all_labels, y=lr_forecast_data, name="Linear regression forecast",
    line=dict(color="#D85A30", width=2, dash="dash"),
    mode="lines+markers", marker=dict(size=6, symbol="triangle-up"),
))
if show_ma:
    ma_data = [None] * (len(months) - 1) + [revenue[-1]] + ma_forecast
    fig.add_trace(go.Scatter(
        x=all_labels, y=ma_data, name=f"Moving avg ({ma_window}m)",
        line=dict(color="#378ADD", width=2, dash="dot"),
        mode="lines+markers", marker=dict(size=5),
    ))
fig.update_layout(
    height=340, margin=dict(t=10, b=10, l=10, r=10),
    legend=dict(orientation="h", y=1.08),
    yaxis_title="Revenue ($)",
    xaxis=dict(tickangle=45),
)
st.plotly_chart(fig, use_container_width=True)

# ── Forecast summary ────────────────────────────────────────────────────────────
with st.expander("Forecast details", expanded=True):
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Linear regression forecast**")
        forecast_df = pd.DataFrame({
            "Month": forecast_labels,
            "Forecast ($)": [f"${v:,.0f}" for v in lr["forecast"]],
        })
        st.dataframe(forecast_df, hide_index=True, use_container_width=True)
        st.caption(f"Slope: ${lr['slope']:,}/month | MAE: ${lr['mae']:,} | R²: {lr['r2']}")

    with col2:
        if show_ma:
            st.markdown(f"**Moving average forecast ({ma_window}-month window)**")
            ma_df = pd.DataFrame({
                "Month": forecast_labels,
                "Forecast ($)": [f"${v:,.0f}" for v in ma_forecast],
            })
            st.dataframe(ma_df, hide_index=True, use_container_width=True)

st.divider()

# ── Product breakdown + regional ───────────────────────────────────────────────
if products:
    col_prod, col_region = st.columns(2)

    with col_prod:
        st.subheader("Revenue by product")
        fig_prod = px.pie(
            names=list(products.keys()),
            values=list(products.values()),
            color_discrete_sequence=["#1D9E75", "#D85A30", "#378ADD", "#BA7517", "#888780"],
            hole=0.5,
        )
        fig_prod.update_layout(height=280, margin=dict(t=10, b=10), showlegend=True,
                                legend=dict(orientation="h", y=-0.1))
        st.plotly_chart(fig_prod, use_container_width=True)

    with col_region:
        st.subheader("Revenue by region")
        fig_region = px.bar(
            x=list(regions.keys()),
            y=list(regions.values()),
            color_discrete_sequence=["#378ADD"],
            labels={"x": "Region", "y": "Revenue ($)"},
        )
        fig_region.update_layout(height=280, margin=dict(t=10, b=10))
        st.plotly_chart(fig_region, use_container_width=True)

st.divider()

# ── Growth rate chart ──────────────────────────────────────────────────────────
st.subheader("Month-over-month growth %")
colours = ["#1D9E75" if g >= 0 else "#E24B4A" for g in growth]
fig_growth = go.Figure(go.Bar(
    x=months[1:], y=growth,
    marker_color=colours,
    marker_line_width=0,
))
fig_growth.update_layout(
    height=240, margin=dict(t=10, b=10, l=10, r=10),
    yaxis_title="Growth (%)",
    yaxis=dict(ticksuffix="%"),
    xaxis=dict(tickangle=45),
)
st.plotly_chart(fig_growth, use_container_width=True)

st.divider()

# ── Raw data + export ──────────────────────────────────────────────────────────
with st.expander("Raw data & export"):
    raw_df = pd.DataFrame({
        "Month": months,
        "Revenue ($)": revenue,
        "Units sold": units,
        "MoM Growth (%)": [None] + growth,
        "LR Fitted ($)": lr["fitted"],
    })
    st.dataframe(raw_df, use_container_width=True, hide_index=True)
    csv = raw_df.to_csv(index=False)
    st.download_button("📥 Download as CSV", csv, "sales_data.csv", "text/csv")

st.divider()
st.caption("ML model: scikit-learn LinearRegression · Dashboard: Streamlit + Plotly")
