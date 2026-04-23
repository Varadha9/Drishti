"""
Dashboard Page: Climate Monitoring
"""
import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta

st.set_page_config(page_title="Drishti — Climate", layout="wide", page_icon="🌡️")
st.title("🌡️ Climate Monitoring")
st.caption("Temperature anomalies · Rainfall deficit · Urban heat islands · Deforestation")

rng = np.random.default_rng(7)
months = [datetime(2024, 1, 1) + timedelta(days=30 * i) for i in range(12)]
month_labels = [m.strftime("%b") for m in months]

with st.sidebar:
    region = st.selectbox("Region", ["All India", "Odisha", "Maharashtra", "Rajasthan", "Assam"])
    year = st.selectbox("Year", [2024, 2023, 2022])

# ── Temperature & Rainfall ─────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.subheader("🌡️ Temperature Anomaly (°C vs 1981–2010 baseline)")
    temp_anomaly = rng.normal(0.8, 0.4, 12)   # simulated warming trend
    colors = ["#e74c3c" if t > 0 else "#3498db" for t in temp_anomaly]
    fig = go.Figure(go.Bar(x=month_labels, y=temp_anomaly, marker_color=colors))
    fig.add_hline(y=0, line_color="black", line_width=1)
    fig.update_layout(height=300, margin=dict(t=10, b=10), yaxis_title="Anomaly (°C)")
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("🌧️ Rainfall vs Normal (mm)")
    normal_rain = np.array([10, 12, 15, 25, 60, 180, 280, 260, 170, 80, 30, 12])
    actual_rain = normal_rain * rng.uniform(0.5, 1.3, 12)
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(x=month_labels, y=actual_rain, name="Actual", marker_color="#3498db"))
    fig2.add_trace(go.Scatter(x=month_labels, y=normal_rain, name="Normal", line=dict(color="orange", dash="dash")))
    fig2.update_layout(height=300, margin=dict(t=10, b=10), yaxis_title="Rainfall (mm)", legend=dict(orientation="h"))
    st.plotly_chart(fig2, use_container_width=True)

# ── Forest Cover & Urban Sprawl ────────────────────────────────────────────
col3, col4 = st.columns(2)

with col3:
    st.subheader("🌳 Forest Cover Change (%)")
    years = list(range(2015, 2025))
    forest_cover = 22.5 - rng.uniform(0.1, 0.4, 10).cumsum()
    fig3 = go.Figure(go.Scatter(
        x=years, y=forest_cover, fill="tozeroy",
        line=dict(color="green"), fillcolor="rgba(46,204,113,0.3)",
    ))
    fig3.update_layout(height=280, margin=dict(t=10, b=10), yaxis_title="Forest Cover (%)")
    st.plotly_chart(fig3, use_container_width=True)

with col4:
    st.subheader("🏙️ Urban Sprawl Index")
    urban_idx = 1.0 + rng.uniform(0.05, 0.15, 10).cumsum()
    fig4 = go.Figure(go.Scatter(
        x=years, y=urban_idx, fill="tozeroy",
        line=dict(color="#e67e22"), fillcolor="rgba(230,126,34,0.3)",
    ))
    fig4.update_layout(height=280, margin=dict(t=10, b=10), yaxis_title="Urban Index (normalized)")
    st.plotly_chart(fig4, use_container_width=True)

# ── Climate Metrics ────────────────────────────────────────────────────────
st.subheader("📊 Key Climate Indicators")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Avg Temp Anomaly", "+0.82°C", "+0.12°C vs last year")
m2.metric("Rainfall Deficit", "-14%", "-3% vs last year")
m3.metric("Forest Cover", "21.7%", "-0.3% vs 2023")
m4.metric("Urban Heat Islands", "12 cities", "+2 vs 2023")
