"""
Dashboard Page: Live Alerts
"""
import streamlit as st
import requests
import pandas as pd
import folium
from streamlit_folium import st_folium

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Drishti — Alerts", layout="wide", page_icon="⚠️")
st.title("⚠️ Live Disaster Alerts")
st.caption("Rule-based + AI-powered alerts from NDWI/NDVI indices")

col1, col2 = st.columns(2)

with col1:
    district = st.selectbox("Select District", [
        "Puri", "Brahmapur", "Ganjam", "Vidarbha", "Marathwada",
        "Sundarbans", "Kutch", "Dhemaji", "Bundelkhand",
    ])
    ndwi = st.slider("NDWI (Water Index)", -1.0, 1.0, 0.35, 0.01)
    ndvi = st.slider("NDVI (Vegetation Index)", -1.0, 1.0, 0.18, 0.01)
    check_btn = st.button("🔔 Check Alerts", use_container_width=True)

with col2:
    if check_btn:
        try:
            resp = requests.post(f"{API_URL}/alerts/", json={
                "district": district, "ndwi": ndwi, "ndvi": ndvi
            }, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            alerts = data.get("alerts", [])

            if alerts:
                for a in alerts:
                    severity_pct = f"{a['severity']:.0%}"
                    if a["severity"] > 0.7:
                        st.error(f"🚨 **{a['alert_type'].upper()}** — {a['message_en']}")
                    elif a["severity"] > 0.4:
                        st.warning(f"⚠️ **{a['alert_type'].upper()}** — {a['message_en']}")
                    else:
                        st.info(f"ℹ️ {a['message_en']}")
                    if a.get("message_hi"):
                        st.caption(a["message_hi"])
            else:
                st.success("✅ No alerts for this district. Conditions are normal.")
        except requests.exceptions.ConnectionError:
            st.error("API not reachable. Start with: `python -m api.main`")

# ── Risk Districts Map ─────────────────────────────────────────────────────
st.subheader("🗺️ High-Risk Districts — India")
try:
    resp = requests.get(f"{API_URL}/alerts/districts", timeout=5)
    districts = resp.json().get("districts", {})
except Exception:
    from utils.geo import RISK_DISTRICTS
    districts = RISK_DISTRICTS

m = folium.Map(location=[22.0, 82.0], zoom_start=5, tiles="CartoDB positron")
COLOR = {"flood": "blue", "drought": "orange", "cyclone": "red", "fire": "darkred"}

for name, info in districts.items():
    color = COLOR.get(info["risks"][0], "gray")
    folium.Marker(
        location=[info["lat"], info["lon"]],
        tooltip=f"{name}, {info['state']} | Risks: {', '.join(info['risks'])}",
        icon=folium.Icon(color=color, icon="exclamation-sign"),
    ).add_to(m)

st_folium(m, width=900, height=450)

# ── Risk Table ─────────────────────────────────────────────────────────────
st.subheader("📋 District Risk Registry")
rows = [{"District": k, "State": v["state"], "Risks": ", ".join(v["risks"]),
         "Lat": v["lat"], "Lon": v["lon"]} for k, v in districts.items()]
st.dataframe(pd.DataFrame(rows), use_container_width=True)
