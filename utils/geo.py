"""
Geo Utilities — district/state lookup, bounding boxes, GeoJSON helpers.
"""
import json
from pathlib import Path
from typing import Optional
import numpy as np


# Approximate bounding boxes for Indian states (lon_min, lat_min, lon_max, lat_max)
STATE_BBOX = {
    "Odisha":         (81.37, 17.78, 87.49, 22.57),
    "Maharashtra":    (72.66, 15.61, 80.90, 22.02),
    "Assam":          (89.70, 24.10, 96.02, 27.98),
    "Gujarat":        (68.16, 20.17, 74.47, 24.71),
    "Tamil Nadu":     (76.23, 8.07,  80.35, 13.57),
    "West Bengal":    (85.83, 21.63, 89.88, 27.22),
    "Andhra Pradesh": (76.76, 12.62, 84.76, 19.92),
    "Uttar Pradesh":  (77.09, 23.87, 84.63, 30.41),
    "Rajasthan":      (69.48, 23.06, 78.27, 30.19),
    "Kerala":         (74.86, 8.18,  77.42, 12.79),
}

# High-risk districts with coordinates
RISK_DISTRICTS = {
    "Puri":        {"state": "Odisha",      "lat": 19.81, "lon": 85.83, "risks": ["flood", "cyclone"]},
    "Brahmapur":   {"state": "Odisha",      "lat": 19.31, "lon": 84.79, "risks": ["flood"]},
    "Ganjam":      {"state": "Odisha",      "lat": 19.39, "lon": 84.69, "risks": ["cyclone", "flood"]},
    "Vidarbha":    {"state": "Maharashtra", "lat": 20.70, "lon": 78.60, "risks": ["drought"]},
    "Marathwada":  {"state": "Maharashtra", "lat": 18.40, "lon": 76.58, "risks": ["drought"]},
    "Sundarbans":  {"state": "West Bengal", "lat": 21.94, "lon": 88.90, "risks": ["cyclone", "flood"]},
    "Kutch":       {"state": "Gujarat",     "lat": 23.73, "lon": 69.86, "risks": ["drought", "cyclone"]},
    "Dhemaji":     {"state": "Assam",       "lat": 27.48, "lon": 94.57, "risks": ["flood"]},
    "Bundelkhand": {"state": "Uttar Pradesh","lat": 25.20, "lon": 79.90, "risks": ["drought"]},
}


def get_district_info(district: str) -> Optional[dict]:
    return RISK_DISTRICTS.get(district)


def get_state_bbox(state: str) -> Optional[tuple]:
    return STATE_BBOX.get(state)


def bbox_to_geojson(bbox: tuple, properties: dict = None) -> dict:
    """Convert (min_lon, min_lat, max_lon, max_lat) to GeoJSON Polygon."""
    min_lon, min_lat, max_lon, max_lat = bbox
    return {
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                [min_lon, min_lat], [max_lon, min_lat],
                [max_lon, max_lat], [min_lon, max_lat],
                [min_lon, min_lat],
            ]],
        },
        "properties": properties or {},
    }


def alerts_to_geojson(alerts: list[dict]) -> dict:
    """Convert list of alert dicts to GeoJSON FeatureCollection."""
    features = []
    for a in alerts:
        info = RISK_DISTRICTS.get(a.get("district", ""), {})
        if not info:
            continue
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [info["lon"], info["lat"]]},
            "properties": {
                "alert_type": a.get("alert_type"),
                "severity": a.get("severity"),
                "confidence": a.get("confidence"),
                "message": a.get("message_en"),
                "timestamp": a.get("timestamp"),
            },
        })
    return {"type": "FeatureCollection", "features": features}


def pixel_to_latlon(row: int, col: int, transform) -> tuple[float, float]:
    """Convert raster pixel (row, col) to (lat, lon) using rasterio transform."""
    lon = transform.c + col * transform.a
    lat = transform.f + row * transform.e
    return lat, lon


def compute_affected_area_km2(mask: np.ndarray, pixel_size_m: float = 10.0) -> float:
    """Estimate affected area in km² from a binary mask."""
    return float(mask.sum() * pixel_size_m ** 2 / 1e6)
