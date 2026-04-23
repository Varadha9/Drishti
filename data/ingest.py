"""
EO Data Ingestion — downloads Sentinel-1/2 tiles via Google Earth Engine
and ISRO Bhuvan WMS layers.
"""
import os
import ee
import requests
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional


def init_gee(service_account: Optional[str] = None, key_file: Optional[str] = None):
    """Initialize GEE. Uses service account if provided, else interactive auth."""
    if service_account and key_file:
        credentials = ee.ServiceAccountCredentials(service_account, key_file)
        ee.Initialize(credentials)
    else:
        ee.Authenticate()
        ee.Initialize()


def get_sentinel2_tile(
    lon: float, lat: float,
    start_date: str,
    end_date: str,
    out_dir: str = "data/raw",
    cloud_pct: int = 20,
) -> str:
    """Download least-cloudy Sentinel-2 RGB+NIR tile for a point."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    point = ee.Geometry.Point([lon, lat])
    region = point.buffer(10000).bounds()  # ~10km buffer

    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_pct))
        .sort("CLOUDY_PIXEL_PERCENTAGE")
        .first()
        .select(["B2", "B3", "B4", "B8"])  # Blue, Green, Red, NIR
    )

    url = s2.getDownloadURL({
        "region": region,
        "scale": 10,
        "format": "GEO_TIFF",
        "bands": ["B2", "B3", "B4", "B8"],
    })

    fname = f"{out_dir}/s2_{lon:.3f}_{lat:.3f}_{start_date}.tif"
    _download(url, fname)
    return fname


def get_sentinel1_tile(
    lon: float, lat: float,
    start_date: str,
    end_date: str,
    out_dir: str = "data/raw",
) -> str:
    """Download Sentinel-1 SAR (VV+VH) tile."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    point = ee.Geometry.Point([lon, lat])
    region = point.buffer(10000).bounds()

    s1 = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .first()
        .select(["VV", "VH"])
    )

    url = s1.getDownloadURL({
        "region": region,
        "scale": 10,
        "format": "GEO_TIFF",
    })

    fname = f"{out_dir}/s1_{lon:.3f}_{lat:.3f}_{start_date}.tif"
    _download(url, fname)
    return fname


def get_bhuvan_wms(
    layer: str,
    bbox: tuple,  # (min_lon, min_lat, max_lon, max_lat)
    width: int = 512,
    height: int = 512,
    out_dir: str = "data/raw",
) -> str:
    """
    Download ISRO Bhuvan WMS layer as PNG.
    Common layers: 'india_flood_hazard', 'lulc_2019_20', 'drought_monitor'
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    base = "https://bhuvan-vec2.nrsc.gov.in/bhuvan/wms"
    params = {
        "SERVICE": "WMS", "VERSION": "1.1.1", "REQUEST": "GetMap",
        "LAYERS": layer, "STYLES": "",
        "SRS": "EPSG:4326",
        "BBOX": ",".join(map(str, bbox)),
        "WIDTH": width, "HEIGHT": height,
        "FORMAT": "image/png",
    }
    resp = requests.get(base, params=params, timeout=30)
    resp.raise_for_status()
    fname = f"{out_dir}/bhuvan_{layer}_{bbox[0]:.2f}_{bbox[1]:.2f}.png"
    with open(fname, "wb") as f:
        f.write(resp.content)
    return fname


def get_imd_rainfall(district: str, state: str, days_back: int = 7) -> dict:
    """
    Fetch IMD district-level rainfall data.
    Returns mock structure — replace with actual IMD API when available.
    """
    end = datetime.utcnow()
    start = end - timedelta(days=days_back)
    # IMD open data endpoint (replace with actual API key + endpoint)
    return {
        "district": district,
        "state": state,
        "period": f"{start.date()} to {end.date()}",
        "rainfall_mm": None,   # populate from IMD API
        "source": "IMD (placeholder — integrate IMD API key)",
    }


def _download(url: str, path: str):
    resp = requests.get(url, stream=True, timeout=120)
    resp.raise_for_status()
    with open(path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
    print(f"Downloaded → {path}")
