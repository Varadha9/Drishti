"""
Export router — generate downloadable JSON/CSV reports from analysis results.
"""
import json
import csv
import io
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional
from datetime import datetime

router = APIRouter(prefix="/export", tags=["export"])


class ExportRequest(BaseModel):
    results: list[dict]
    format: str = "json"   # "json" or "csv"
    title: Optional[str] = "Drishti EO Analysis Report"


@router.post("/report")
def export_report(req: ExportRequest):
    timestamp = datetime.utcnow().isoformat()

    if req.format == "json":
        payload = {
            "title": req.title,
            "generated_at": timestamp,
            "source": "Drishti — Bharat Multimodal EO AI",
            "results": req.results,
        }
        content = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
        return StreamingResponse(
            io.BytesIO(content.encode("utf-8")),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="drishti_report_{timestamp[:10]}.json"'},
        )

    elif req.format == "csv":
        if not req.results:
            return StreamingResponse(io.BytesIO(b""), media_type="text/csv")
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=req.results[0].keys(), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(req.results)
        return StreamingResponse(
            io.BytesIO(buf.getvalue().encode("utf-8")),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="drishti_report_{timestamp[:10]}.csv"'},
        )

    return {"error": "Unsupported format. Use 'json' or 'csv'."}
