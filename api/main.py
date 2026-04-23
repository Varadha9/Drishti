"""
Drishti API — FastAPI backend for multimodal EO queries and alerts.
"""
import io
import torch
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel
from typing import Optional

from models.vision_encoder import EOVisionEncoder
from models.language_encoder import IndicLanguageEncoder
from models.fusion import DrishtiModel, DISASTER_LABELS
from utils.alerts import generate_alert
from api.routes.alerts import router as alerts_router
from api.routes.export import router as export_router

app = FastAPI(
    title="Drishti API",
    version="0.1.0",
    description="Bharat Multimodal EO AI — Disaster Management, Agriculture, Climate",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(alerts_router)
app.include_router(export_router)

# ── Model singletons (loaded once at startup) ──────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
vision_enc = EOVisionEncoder().to(DEVICE)
lang_enc = IndicLanguageEncoder().to(DEVICE)
fusion_model = DrishtiModel().to(DEVICE)
fusion_model.eval()


class QueryResponse(BaseModel):
    query: str
    detected_language: str
    disaster_type: str
    severity: float
    confidence: float
    similarity: float
    alert: Optional[dict] = None


@app.post("/query", response_model=QueryResponse)
async def query_eo(
    query: str = Form(...),
    image: UploadFile = File(...),
    location: str = Form(default="Unknown"),
):
    """Accept a satellite image + natural language query, return disaster analysis."""
    try:
        img_bytes = await image.read()
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img_arr = np.array(pil_img)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    detected_lang = lang_enc.detect_language(query)

    with torch.no_grad():
        v_emb = vision_enc.encode([img_arr], device=DEVICE)
        l_emb = lang_enc.encode([query], device=DEVICE)
        out = fusion_model(v_emb, l_emb)

    probs = torch.softmax(out["disaster_logits"], dim=-1)[0]
    top_idx = int(probs.argmax())
    disaster_type = DISASTER_LABELS[top_idx]
    confidence = float(probs[top_idx])
    severity = float(out["severity"][0])
    similarity = float(out["similarity"][0])

    alert = None
    if disaster_type != "normal" and confidence > 0.5:
        alert = generate_alert(
            disaster_type, severity, confidence, location=location
        ).to_dict()

    return QueryResponse(
        query=query,
        detected_language=detected_lang,
        disaster_type=disaster_type,
        severity=severity,
        confidence=confidence,
        similarity=similarity,
        alert=alert,
    )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": DEVICE,
        "version": "0.1.0",
        "models": {
            "vision": "CLIP ViT-B/32",
            "language": "google/muril-base-cased",
            "fusion": "DrishtiModel",
        },
    }


@app.get("/")
def root():
    return {"message": "🛰️ Drishti API — Bharat Multimodal EO AI", "docs": "/docs"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)
