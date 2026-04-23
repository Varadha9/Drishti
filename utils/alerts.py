"""
Alert Engine — generates disaster alerts from spectral indices & model outputs.
"""
import numpy as np
from dataclasses import dataclass
from typing import Optional
from datetime import datetime


@dataclass
class Alert:
    alert_type: str
    severity: float          # 0–1
    district: Optional[str]
    state: Optional[str]
    confidence: float
    timestamp: str
    message_en: str
    message_hi: Optional[str] = None
    bbox: Optional[tuple] = None  # (min_lon, min_lat, max_lon, max_lat)

    def to_dict(self) -> dict:
        return self.__dict__


ALERT_TEMPLATES = {
    "flood": {
        "en": "⚠️ Flood risk detected in {location}. NDWI={ndwi:.2f}. Severity: {severity:.0%}.",
        "hi": "⚠️ {location} में बाढ़ का खतरा। NDWI={ndwi:.2f}। गंभीरता: {severity:.0%}।",
    },
    "drought": {
        "en": "🌵 Drought stress in {location}. NDVI={ndvi:.2f}. Severity: {severity:.0%}.",
        "hi": "🌵 {location} में सूखे का तनाव। NDVI={ndvi:.2f}। गंभीरता: {severity:.0%}।",
    },
    "cyclone": {
        "en": "🌀 Cyclone activity detected near {location}. Severity: {severity:.0%}.",
        "hi": "🌀 {location} के पास चक्रवात गतिविधि। गंभीरता: {severity:.0%}।",
    },
    "fire": {
        "en": "🔥 Fire/heat anomaly in {location}. Severity: {severity:.0%}.",
        "hi": "🔥 {location} में आग/ताप विसंगति। गंभीरता: {severity:.0%}।",
    },
}


def generate_alert(
    alert_type: str,
    severity: float,
    confidence: float,
    location: str = "Unknown",
    indices: Optional[dict] = None,
    bbox: Optional[tuple] = None,
) -> Alert:
    indices = indices or {}
    tmpl = ALERT_TEMPLATES.get(alert_type, {})
    fmt = dict(location=location, severity=severity, **indices)

    return Alert(
        alert_type=alert_type,
        severity=severity,
        district=location,
        state=None,
        confidence=confidence,
        timestamp=datetime.utcnow().isoformat(),
        message_en=tmpl.get("en", f"{alert_type} alert in {location}").format(**fmt),
        message_hi=tmpl.get("hi", "").format(**fmt) if "hi" in tmpl else None,
        bbox=bbox,
    )


def threshold_alerts(ndwi: np.ndarray, ndvi: np.ndarray, location: str = "Unknown") -> list[Alert]:
    """Rule-based alerts from spectral indices (fast, no model needed)."""
    alerts = []
    mean_ndwi = float(ndwi.mean())
    mean_ndvi = float(ndvi.mean())

    if mean_ndwi > 0.3:
        alerts.append(generate_alert(
            "flood", severity=min(mean_ndwi, 1.0), confidence=0.85,
            location=location, indices={"ndwi": mean_ndwi}
        ))
    if mean_ndvi < 0.2:
        alerts.append(generate_alert(
            "drought", severity=1 - max(mean_ndvi, 0), confidence=0.80,
            location=location, indices={"ndvi": mean_ndvi}
        ))
    return alerts
