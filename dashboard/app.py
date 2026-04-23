"""
Drishti Dashboard — Streamlit app for EO visualization, alerts, and NL queries.
"""
import streamlit as st
import folium
from streamlit_folium import st_folium
import plotly.graph_objects as go
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Drishti — Bharat EO AI", layout="wide", page_icon="🛰️")
st.title("🛰️ Drishti — Bharat Multimodal EO AI")
st.caption("Disaster Management · Agriculture · Climate · Urban Growth")

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Query Panel")
    query = st.text_area(
        "Ask in any Indian language or English",
        placeholder="Which districts in Odisha are at flood risk this week?\nओडिशा में बाढ़ का खतरा कहाँ है?",
        height=100,
    )
    uploaded = st.file_uploader("Upload EO Image (GeoTIFF / PNG / JPG)", type=["tif", "tiff", "png", "jpg"])
    location = st.text_input("Location / District", value="Puri, Odisha")
    run_btn = st.button("🔍 Analyze", use_container_width=True)

# ── Map ────────────────────────────────────────────────────────────────────
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("🗺️ EO Map")
    m = folium.Map(location=[20.5937, 78.9629], zoom_start=5, tiles="CartoDB positron")

    # Sample flood zone overlay (replace with real GeoJSON from ISRO Bhuvan)
    sample_zones = [
        {"name": "Puri", "lat": 19.81, "lon": 85.83, "type": "flood", "severity": 0.78},
        {"name": "Brahmapur", "lat": 19.31, "lon": 84.79, "type": "flood", "severity": 0.62},
        {"name": "Vidarbha", "lat": 20.70, "lon": 78.60, "type": "drought", "severity": 0.71},
        {"name": "Sundarbans", "lat": 21.94, "lon": 88.90, "type": "cyclone", "severity": 0.55},
    ]
    COLOR_MAP = {"flood": "blue", "drought": "orange", "cyclone": "red", "fire": "darkred", "normal": "green"}

    for z in sample_zones:
        folium.CircleMarker(
            location=[z["lat"], z["lon"]],
            radius=12 * z["severity"],
            color=COLOR_MAP.get(z["type"], "gray"),
            fill=True,
            fill_opacity=0.6,
            tooltip=f"{z['name']} | {z['type'].upper()} | Severity: {z['severity']:.0%}",
        ).add_to(m)

    st_folium(m, width=700, height=450)

# ── Analysis Result ────────────────────────────────────────────────────────
with col2:
    st.subheader("📊 Analysis Result")

    if run_btn:
        if not uploaded or not query:
            st.warning("Please upload an image and enter a query.")
        else:
            with st.spinner("Running multimodal analysis..."):
                try:
                    resp = requests.post(
                        f"{API_URL}/query",
                        data={"query": query, "location": location},
                        files={"image": (uploaded.name, uploaded.read(), uploaded.type)},
                        timeout=60,
                    )
                    resp.raise_for_status()
                    result = resp.json()

                    st.success(f"**Disaster Type:** {result['disaster_type'].upper()}")
                    st.metric("Severity", f"{result['severity']:.0%}")
                    st.metric("Confidence", f"{result['confidence']:.0%}")
                    st.metric("Query–Image Similarity", f"{result['similarity']:.2f}")
                    st.info(f"Detected Language: `{result['detected_language']}`")

                    if result.get("alert"):
                        a = result["alert"]
                        st.error(a["message_en"])
                        if a.get("message_hi"):
                            st.warning(a["message_hi"])
                except requests.exceptions.ConnectionError:
                    st.error("API not reachable. Start the API with: `python -m api.main`")
                except Exception as e:
                    st.error(f"Error: {e}")
    else:
        st.info("Upload an EO image and enter a query to begin analysis.")

# ── Time-series chart ──────────────────────────────────────────────────────
st.subheader("📈 NDVI / NDWI Trend (Sample — Odisha)")
dates = [datetime(2024, 1, 1) + timedelta(weeks=i) for i in range(26)]
ndvi = 0.4 + 0.2 * np.sin(np.linspace(0, 2 * np.pi, 26)) + np.random.normal(0, 0.02, 26)
ndwi = 0.1 + 0.3 * np.sin(np.linspace(np.pi / 2, 5 * np.pi / 2, 26)) + np.random.normal(0, 0.02, 26)

fig = go.Figure()
fig.add_trace(go.Scatter(x=dates, y=ndvi, name="NDVI (Vegetation)", line=dict(color="green")))
fig.add_trace(go.Scatter(x=dates, y=ndwi, name="NDWI (Water)", line=dict(color="blue")))
fig.add_hline(y=0.3, line_dash="dash", line_color="blue", annotation_text="Flood threshold")
fig.add_hline(y=0.2, line_dash="dash", line_color="orange", annotation_text="Drought threshold")
fig.update_layout(height=300, margin=dict(t=20, b=20), legend=dict(orientation="h"))
st.plotly_chart(fig, use_container_width=True)
