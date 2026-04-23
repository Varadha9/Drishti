"""
Alerts router — rule-based and model-based alert endpoints.
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
import numpy as np

from utils.alerts import threshold_alerts, generate_alert, Alert
from utils.geo import get_district_info, alerts_to_geojson

router = APIRouter(prefix="/alerts", tags=["alerts"])


class AlertRequest(BaseModel):
    district: str
    ndwi: Optional[float] = None
    ndvi: Optional[float] = None
    disaster_type: Optional[str] = None
    severity: Optional[float] = None
    confidence: Optional[float] = None


class AlertsResponse(BaseModel):
    district: str
    alerts: list[dict]
    geojson: dict


@router.post("/", response_model=AlertsResponse)
def create_alert(req: AlertRequest):
    alerts = []

    if req.ndwi is not None and req.ndvi is not None:
        # Rule-based from spectral indices
        ndwi_arr = np.array([[req.ndwi]])
        ndvi_arr = np.array([[req.ndvi]])
        rule_alerts = threshold_alerts(ndwi_arr, ndvi_arr, location=req.district)
        alerts.extend([a.to_dict() for a in rule_alerts])

    elif req.disaster_type and req.severity is not None:
        # Model-based alert
        alert = generate_alert(
            req.disaster_type,
            req.severity,
            req.confidence or 0.8,
            location=req.district,
        )
        alerts.append(alert.to_dict())

    else:
        raise HTTPException(status_code=400, detail="Provide ndwi+ndvi or disaster_type+severity.")

    return AlertsResponse(
        district=req.district,
        alerts=alerts,
        geojson=alerts_to_geojson(alerts),
    )


@router.get("/districts")
def list_risk_districts():
    from utils.geo import RISK_DISTRICTS
    return {"districts": RISK_DISTRICTS}


@router.get("/district/{district}")
def get_district(district: str):
    info = get_district_info(district)
    if not info:
        raise HTTPException(status_code=404, detail=f"District '{district}' not found.")
    return info
