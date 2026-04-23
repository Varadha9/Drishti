"""
Dashboard Page: Agriculture Advisory
"""
import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta

st.set_page_config(page_title="Drishti — Agriculture", layout="wide", page_icon="🌾")
st.title("🌾 Agriculture Advisory")
st.caption("Crop health monitoring · Drought stress · Yield prediction")

# ── Sidebar controls ───────────────────────────────────────────────────────
with st.sidebar:
    state = st.selectbox("State", ["Odisha", "Maharashtra", "Punjab", "Andhra Pradesh", "Tamil Nadu"])
    crop = st.selectbox("Crop", ["Rice", "Wheat", "Cotton", "Sugarcane", "Soybean", "Groundnut"])
    season = st.selectbox("Season", ["Kharif 2024", "Rabi 2023-24", "Zaid 2024"])

# ── NDVI Heatmap ───────────────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.subheader("🌿 NDVI Crop Health Map")
    rng = np.random.default_rng(42)
    ndvi_grid = rng.uniform(0.1, 0.8, (20, 20))
    # Simulate drought patches
    ndvi_grid[5:10, 5:10] = rng.uniform(0.05, 0.18, (5, 5))
    ndvi_grid[14:18, 12:17] = rng.uniform(0.05, 0.15, (4, 5))

    fig = px.imshow(
        ndvi_grid,
        color_continuous_scale="RdYlGn",
        zmin=0, zmax=1,
        labels={"color": "NDVI"},
        title=f"{state} — {crop} NDVI ({season})",
    )
    fig.update_layout(height=350, margin=dict(t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("📊 Crop Stress Distribution")
    ndvi_flat = ndvi_grid.flatten()
    healthy = (ndvi_flat > 0.4).sum()
    moderate = ((ndvi_flat > 0.2) & (ndvi_flat <= 0.4)).sum()
    stressed = (ndvi_flat <= 0.2).sum()

    fig2 = go.Figure(go.Pie(
        labels=["Healthy (NDVI>0.4)", "Moderate (0.2–0.4)", "Stressed (<0.2)"],
        values=[healthy, moderate, stressed],
        marker_colors=["#2ecc71", "#f39c12", "#e74c3c"],
        hole=0.4,
    ))
    fig2.update_layout(height=350, margin=dict(t=40, b=10))
    st.plotly_chart(fig2, use_container_width=True)

# ── Seasonal NDVI trend ────────────────────────────────────────────────────
st.subheader("📈 Seasonal NDVI Trend")
dates = [datetime(2024, 6, 1) + timedelta(weeks=i) for i in range(20)]
ndvi_trend = 0.2 + 0.5 * np.sin(np.linspace(0, np.pi, 20)) + rng.normal(0, 0.02, 20)
ndvi_prev = 0.2 + 0.55 * np.sin(np.linspace(0, np.pi, 20)) + rng.normal(0, 0.02, 20)

fig3 = go.Figure()
fig3.add_trace(go.Scatter(x=dates, y=ndvi_trend, name="2024 Season", line=dict(color="green", width=2)))
fig3.add_trace(go.Scatter(x=dates, y=ndvi_prev, name="2023 Season", line=dict(color="gray", dash="dash")))
fig3.add_hline(y=0.2, line_dash="dot", line_color="red", annotation_text="Drought threshold")
fig3.update_layout(height=280, margin=dict(t=10, b=10), yaxis_title="NDVI", legend=dict(orientation="h"))
st.plotly_chart(fig3, use_container_width=True)

# ── Advisory ───────────────────────────────────────────────────────────────
st.subheader("💡 AI Advisory")
stressed_pct = stressed / len(ndvi_flat)
if stressed_pct > 0.3:
    st.error(f"🚨 {stressed_pct:.0%} of {crop} fields show drought stress. Immediate irrigation recommended.")
    st.warning("📋 Advisory: Apply micro-irrigation. Contact nearest Krishi Vigyan Kendra.")
elif stressed_pct > 0.1:
    st.warning(f"⚠️ {stressed_pct:.0%} of fields show moderate stress. Monitor soil moisture.")
else:
    st.success(f"✅ {crop} crop health is good. Continue standard agronomic practices.")
