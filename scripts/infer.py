"""
Inference script — batch analyze EO images from a directory.
Usage: python scripts/infer.py --img_dir data/raw --query "flood risk?" --out results.json
"""
import argparse
import json
import torch
import numpy as np
from pathlib import Path
from PIL import Image

from models.vision_encoder import EOVisionEncoder
from models.language_encoder import IndicLanguageEncoder
from models.fusion import DrishtiModel, DISASTER_LABELS
from utils.alerts import generate_alert, threshold_alerts
from data.preprocessing import compute_ndvi, compute_ndwi


def load_model(weights: str | None, device: str) -> tuple:
    vision_enc = EOVisionEncoder().to(device)
    lang_enc = IndicLanguageEncoder().to(device)
    model = DrishtiModel().to(device)
    if weights and Path(weights).exists():
        model.load_state_dict(torch.load(weights, map_location=device))
        print(f"Loaded weights from {weights}")
    model.eval()
    return vision_enc, lang_enc, model


def infer_image(
    img_path: str,
    query: str,
    vision_enc, lang_enc, model,
    device: str,
    location: str = "Unknown",
) -> dict:
    img = np.array(Image.open(img_path).convert("RGB"))

    with torch.no_grad():
        v_emb = vision_enc.encode([img], device)
        l_emb = lang_enc.encode([query], device)
        out = model(v_emb, l_emb)

    probs = torch.softmax(out["disaster_logits"], dim=-1)[0]
    top_idx = int(probs.argmax())
    disaster_type = DISASTER_LABELS[top_idx]
    confidence = float(probs[top_idx])
    severity = float(out["severity"][0])

    result = {
        "image": str(img_path),
        "query": query,
        "disaster_type": disaster_type,
        "confidence": round(confidence, 4),
        "severity": round(severity, 4),
        "similarity": round(float(out["similarity"][0]), 4),
        "all_probs": {l: round(float(p), 4) for l, p in zip(DISASTER_LABELS, probs)},
        "alert": None,
    }

    if disaster_type != "normal" and confidence > 0.5:
        alert = generate_alert(disaster_type, severity, confidence, location=location)
        result["alert"] = alert.to_dict()

    return result


def run(img_dir: str, query: str, weights: str | None, out: str, device: str, location: str):
    vision_enc, lang_enc, model = load_model(weights, device)
    img_paths = list(Path(img_dir).glob("*.png")) + list(Path(img_dir).glob("*.jpg")) + \
                list(Path(img_dir).glob("*.tif"))

    if not img_paths:
        print(f"No images found in {img_dir}")
        return

    results = []
    for p in img_paths:
        print(f"Processing {p.name}...")
        r = infer_image(str(p), query, vision_enc, lang_enc, model, device, location)
        results.append(r)
        print(f"  → {r['disaster_type']} (conf={r['confidence']:.2%}, sev={r['severity']:.2%})")

    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nResults saved -> {out}  ({len(results)} images)")

    # Summary
    from collections import Counter
    counts = Counter(r["disaster_type"] for r in results)
    print("\nSummary:")
    for label, count in counts.most_common():
        print(f"  {label:10s}: {count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_dir", required=True)
    parser.add_argument("--query", default="What disaster is visible in this image?")
    parser.add_argument("--weights", default=None, help="Path to drishti_fusion.pt")
    parser.add_argument("--out", default="results.json")
    parser.add_argument("--location", default="Unknown")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    run(args.img_dir, args.query, args.weights, args.out, args.device, args.location)
