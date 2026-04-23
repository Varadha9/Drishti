"""
Generate synthetic labeled EO training data for bootstrapping.
Creates realistic-looking satellite image tiles + annotations.json
Usage: python scripts/generate_sample_data.py --n 200 --out data/labeled
"""
import argparse
import json
import numpy as np
from pathlib import Path
from PIL import Image


DISASTER_LABELS = ["flood", "drought", "cyclone", "fire", "normal"]

QUERIES = {
    "flood":   ["Which areas are flooded?", "बाढ़ प्रभावित क्षेत्र कौन से हैं?",
                "ఏ ప్రాంతాలు వరదలతో ప్రభావితమయ్యాయి?", "Flood affected zones?"],
    "drought": ["Is there drought stress here?", "क्या यहाँ सूखे का खतरा है?",
                "இங்கு வறட்சி உள்ளதா?", "Show drought affected farmland."],
    "cyclone": ["Detect cyclone activity.", "चक्रवात की स्थिति बताएं।",
                "ঘূর্ণিঝড়ের অবস্থান কোথায়?", "Cyclone wind patterns?"],
    "fire":    ["Fire hotspots detected?", "आग के क्षेत्र दिखाएं।",
                "காட்டுத் தீ உள்ளதா?", "Forest fire detection."],
    "normal":  ["Normal vegetation health.", "सामान्य स्थिति है।",
                "No disaster detected.", "Crop health looks good."],
}

LOCATIONS = [
    "Puri, Odisha", "Brahmapur, Odisha", "Vidarbha, Maharashtra",
    "Sundarbans, WB", "Kutch, Gujarat", "Coromandel Coast, TN",
    "Brahmaputra Valley, Assam", "Bundelkhand, UP", "Chilika, Odisha",
    "Konkan, Maharashtra",
]


def _make_flood_tile(size=256) -> np.ndarray:
    """Blue-dominant tile simulating flooded area."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :, 2] = np.random.randint(100, 200, (size, size))   # blue channel
    img[:, :, 1] = np.random.randint(30, 80, (size, size))     # some green
    noise = np.random.normal(0, 10, (size, size, 3)).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _make_drought_tile(size=256) -> np.ndarray:
    """Brown/yellow tile simulating drought-stressed land."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :, 0] = np.random.randint(150, 220, (size, size))   # red
    img[:, :, 1] = np.random.randint(120, 180, (size, size))   # green
    img[:, :, 2] = np.random.randint(30, 80, (size, size))     # low blue
    noise = np.random.normal(0, 8, (size, size, 3)).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _make_cyclone_tile(size=256) -> np.ndarray:
    """Spiral cloud pattern simulating cyclone."""
    img = np.full((size, size, 3), 180, dtype=np.uint8)
    cx, cy = size // 2, size // 2
    for i in range(size):
        for j in range(size):
            r = np.sqrt((i - cx) ** 2 + (j - cy) ** 2)
            theta = np.arctan2(i - cy, j - cx)
            spiral = np.sin(r / 10 - theta * 3)
            img[i, j] = np.clip(180 + spiral * 40, 100, 255).astype(np.uint8)
    return img


def _make_fire_tile(size=256) -> np.ndarray:
    """Red/orange hotspot tile simulating fire."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :, 0] = np.random.randint(180, 255, (size, size))   # red
    img[:, :, 1] = np.random.randint(60, 130, (size, size))    # orange
    img[:, :, 2] = np.random.randint(0, 40, (size, size))
    # hotspot blobs
    for _ in range(5):
        cx, cy = np.random.randint(30, size - 30, 2)
        r = np.random.randint(10, 40)
        y, x = np.ogrid[:size, :size]
        mask = (x - cx) ** 2 + (y - cy) ** 2 < r ** 2
        img[mask, 0] = 255
        img[mask, 1] = np.random.randint(80, 140)
    return img


def _make_normal_tile(size=256) -> np.ndarray:
    """Green vegetation tile — normal."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :, 1] = np.random.randint(100, 180, (size, size))   # green
    img[:, :, 0] = np.random.randint(30, 80, (size, size))
    img[:, :, 2] = np.random.randint(20, 60, (size, size))
    noise = np.random.normal(0, 8, (size, size, 3)).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


TILE_GENERATORS = {
    "flood": _make_flood_tile,
    "drought": _make_drought_tile,
    "cyclone": _make_cyclone_tile,
    "fire": _make_fire_tile,
    "normal": _make_normal_tile,
}

SEVERITY_RANGES = {
    "flood": (0.5, 0.95),
    "drought": (0.4, 0.85),
    "cyclone": (0.6, 0.99),
    "fire": (0.5, 0.90),
    "normal": (0.0, 0.1),
}


def generate(n: int, out_dir: str):
    root = Path(out_dir)
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    annotations = []
    rng = np.random.default_rng(42)

    for i in range(n):
        label = DISASTER_LABELS[i % len(DISASTER_LABELS)]
        tile = TILE_GENERATORS[label]()
        fname = f"{label}_{i:04d}.png"
        Image.fromarray(tile).save(img_dir / fname)

        lo, hi = SEVERITY_RANGES[label]
        severity = round(float(rng.uniform(lo, hi)), 3)
        query = rng.choice(QUERIES[label])
        location = rng.choice(LOCATIONS)

        annotations.append({
            "image": fname,
            "query": query,
            "label": label,
            "severity": severity,
            "location": location,
        })

    with open(root / "annotations.json", "w", encoding="utf-8") as f:
        json.dump(annotations, f, ensure_ascii=False, indent=2)

    print(f"Generated {n} samples -> {out_dir}")
    print(f"  Labels: { {l: sum(1 for a in annotations if a['label']==l) for l in DISASTER_LABELS} }")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--out", default="data/labeled")
    args = parser.parse_args()
    generate(args.n, args.out)
