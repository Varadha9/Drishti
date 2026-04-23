"""
EO Data Preprocessing Pipeline
Handles: cloud masking, noise reduction (SAR), geo-referencing, tiling
"""
import numpy as np
import rasterio
from rasterio.windows import Window
from pathlib import Path
from typing import Generator


def load_band(path: str) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        return src.read(), src.meta.copy()


def cloud_mask(optical: np.ndarray, threshold: float = 0.2) -> np.ndarray:
    """Simple brightness-based cloud mask for optical imagery."""
    brightness = optical.mean(axis=0)
    return brightness < (brightness.max() * (1 - threshold))


def lee_filter_sar(sar_band: np.ndarray, size: int = 5) -> np.ndarray:
    """Lee speckle filter for SAR noise reduction."""
    import cv2
    kernel = np.ones((size, size), np.float32) / (size * size)
    mean = cv2.filter2D(sar_band.astype(np.float32), -1, kernel)
    mean_sq = cv2.filter2D(sar_band.astype(np.float32) ** 2, -1, kernel)
    variance = mean_sq - mean ** 2
    noise_var = variance.mean()
    weight = variance / (variance + noise_var + 1e-8)
    return mean + weight * (sar_band - mean)


def compute_ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    return (nir - red) / (nir + red + 1e-8)


def compute_ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    return (green - nir) / (green + nir + 1e-8)


def tile_image(
    image: np.ndarray, tile_size: int = 256, overlap: int = 32
) -> Generator[tuple[np.ndarray, tuple], None, None]:
    """Yield (tile, (row_start, col_start)) for a CHW image."""
    _, h, w = image.shape
    step = tile_size - overlap
    for r in range(0, h - tile_size + 1, step):
        for c in range(0, w - tile_size + 1, step):
            yield image[:, r:r + tile_size, c:c + tile_size], (r, c)


def preprocess_optical(path: str, tile_size: int = 256) -> list[dict]:
    bands, meta = load_band(path)
    mask = cloud_mask(bands)
    bands = bands * mask  # zero out clouds
    tiles = []
    for tile, (r, c) in tile_image(bands, tile_size):
        tiles.append({"tile": tile, "origin": (r, c), "meta": meta, "type": "optical"})
    return tiles


def preprocess_sar(path: str, tile_size: int = 256) -> list[dict]:
    bands, meta = load_band(path)
    filtered = np.stack([lee_filter_sar(b) for b in bands])
    tiles = []
    for tile, (r, c) in tile_image(filtered, tile_size):
        tiles.append({"tile": tile, "origin": (r, c), "meta": meta, "type": "sar"})
    return tiles
