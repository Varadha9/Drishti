"""
Dashboard Page: Export Reports
"""
import streamlit as st
import requests
import json
from datetime import datetime

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Drishti — Export", layout="wide", page_icon="📤")
st.title("📤 Export Reports")
st.caption("Download analysis results as JSON or CSV for decision-makers")

st.info("Paste analysis results from the main Query panel or Alerts page to generate a report.")

sample_results = [
    {"image": "puri_flood_tile.png", "disaster_type": "flood", "confidence": 0.91,
     "severity": 0.78, "location": "Puri, Odisha", "timestamp": datetime.utcnow().isoformat()},
    {"image": "vidarbha_drought.png", "disaster_type": "drought", "confidence": 0.84,
     "severity": 0.71, "location": "Vidarbha, Maharashtra", "timestamp": datetime.utcnow().isoformat()},
]

results_json = st.text_area(
    "Results JSON",
    value=json.dumps(sample_results, indent=2),
    height=250,
)
fmt = st.radio("Export Format", ["json", "csv"], horizontal=True)
title = st.text_input("Report Title", value="Drishti EO Analysis Report")

if st.button("📥 Download Report", use_container_width=True):
    try:
        results = json.loads(results_json)
        resp = requests.post(f"{API_URL}/export/report", json={
            "results": results, "format": fmt, "title": title
        }, timeout=15)
        resp.raise_for_status()
        ext = "json" if fmt == "json" else "csv"
        st.download_button(
            label=f"⬇️ Save {fmt.upper()} Report",
            data=resp.content,
            file_name=f"drishti_report_{datetime.utcnow().date()}.{ext}",
            mime="application/json" if fmt == "json" else "text/csv",
        )
    except json.JSONDecodeError:
        st.error("Invalid JSON in results field.")
    except requests.exceptions.ConnectionError:
        st.error("API not reachable. Start with: `python -m api.main`")
