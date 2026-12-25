"""
FastAPI backend for Broiler Monitoring & Temporal Activity Detection.

Endpoints:
  GET  /                         -> Web UI dashboard
  GET  /api/health               -> Health + device info
  GET  /api/models               -> Discovered YOLO detector & temporal classifier .pt files
  POST /api/models/upload        -> Optional drop-in upload of a new .pt weight file into webapp/models/
  POST /api/detect/image         -> Synchronous single-image YOLO detection
  POST /api/detect/video         -> Starts background video job (Fixed-Box / ByteTrack / Side-by-Side)
  GET  /api/jobs/{job_id}        -> Poll job status, progress, and final analytics
  GET  /api/outputs/{filename}   -> Serve / download annotated image or video
"""

from __future__ import annotations

import json
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from inference import (
    MODELS_DIR,
    OUTPUTS_DIR,
    UPLOADS_DIR,
    WEBAPP_DIR,
    discover_models,
    get_device,
    run_image_detection,
    run_video_pipeline,
)

STATIC_DIR = WEBAPP_DIR / "static"

app = FastAPI(
    title="BroilerVision — Detection & Tracking Studio",
    description="Drop images or videos to detect broilers, compare Fixed-Box vs ByteTrack, and classify 8-frame Stationary vs Moving behavior.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory job registry (thread-safe)
JOBS_LOCK = threading.Lock()
JOBS: Dict[str, Dict] = {}


def _resolve_model_path(model_id: str, kind: str) -> str:
    catalog = discover_models()
    key = "detectors" if kind == "detector" else "classifiers"
    for item in catalog[key]:
        if item["id"] == model_id or item["name"] == model_id:
            return item["path"]
    raise HTTPException(status_code=404, detail=f"{kind.title()} model '{model_id}' not found.")


def _set_job(job_id: str, **updates) -> None:
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(updates)
            JOBS[job_id]["updated_at"] = time.time()


@app.get("/api/health")
def health():
    dev = get_device()
    return {
        "status": "ok",
        "device": str(dev),
        "cuda_available": dev.type == "cuda",
        "models_dir": str(MODELS_DIR),
    }


@app.get("/api/models")
def list_models():
    catalog = discover_models()
    has_mortality_model = any(
        any(k in m["id"].lower() for k in ("mortal", "dead"))
        for m in catalog["detectors"]
    )
    return {
        "device": str(get_device()),
        "detectors": catalog["detectors"],
        "classifiers": catalog["classifiers"],
        "has_mortality_model": has_mortality_model,
        "hint": None if has_mortality_model else (
            "Tip: Drop yolo26l_mortality/weights/best.pt (renamed e.g. yolo26l_mortality.pt) "
            "into webapp/models/ for direct single-image dead-broiler detection."
        ),
    }


@app.post("/api/models/upload")
async def upload_model(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pt"):
        raise HTTPException(status_code=400, detail="Only .pt model weight files are supported.")
    safe_name = Path(file.filename).name
    dst = MODELS_DIR / safe_name
    with open(dst, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return {"uploaded": safe_name, "models": discover_models()}


@app.post("/api/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    detector_id: str = Form(...),
    conf: float = Form(0.30),
    iou: float = Form(0.45),
    imgsz: int = Form(1280),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No image file uploaded.")
    ext = Path(file.filename).suffix.lower() or ".jpg"
    if ext not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        raise HTTPException(status_code=400, detail=f"Unsupported image format: {ext}")

    detector_path = _resolve_model_path(detector_id, "detector")
    uid = uuid.uuid4().hex[:10]
    in_path = UPLOADS_DIR / f"img_{uid}{ext}"
    out_path = OUTPUTS_DIR / f"img_{uid}_det.jpg"

    with open(in_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = run_image_detection(
            image_path=in_path,
            detector_path=detector_path,
            output_path=out_path,
            conf=float(conf),
            iou=float(iou),
            imgsz=int(imgsz),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    result["output_url"] = f"/api/outputs/{result['output_filename']}"
    result["download_url"] = f"/api/outputs/{result['output_filename']}?download=1"
    return result


@app.post("/api/detect/video")
async def detect_video(
    file: UploadFile = File(...),
    detector_id: str = Form(...),
    classifier_id: Optional[str] = Form(None),
    mode: str = Form("side_by_side"),
    conf: float = Form(0.30),
    iou: float = Form(0.45),
    imgsz: int = Form(960),
    frame_step: int = Form(5),
    max_frames: int = Form(300),
    stat_alert_windows: int = Form(4),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No video file uploaded.")
    ext = Path(file.filename).suffix.lower() or ".mp4"
    if ext not in (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"):
        raise HTTPException(status_code=400, detail=f"Unsupported video format: {ext}")
    if mode not in ("bytetrack", "fixed", "side_by_side"):
        raise HTTPException(status_code=400, detail="mode must be one of: bytetrack, fixed, side_by_side")

    detector_path = _resolve_model_path(detector_id, "detector")
    classifier_path: Optional[str] = None
    if classifier_id and classifier_id.lower() not in ("none", "null", ""):
        classifier_path = _resolve_model_path(classifier_id, "classifier")

    job_id = uuid.uuid4().hex[:12]
    in_path = UPLOADS_DIR / f"vid_{job_id}{ext}"
    out_path = OUTPUTS_DIR / f"vid_{job_id}_{mode}.mp4"
    report_path = OUTPUTS_DIR / f"vid_{job_id}_{mode}.json"

    with open(in_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress": 0.0,
            "message": "Queued...",
            "frames_done": 0,
            "frames_total": 0,
            "mode": mode,
            "detector_id": detector_id,
            "classifier_id": classifier_id,
            "created_at": time.time(),
            "updated_at": time.time(),
            "result": None,
            "error": None,
        }

    def _worker():
        _set_job(job_id, status="running", message="Starting video pipeline...")
        try:
            def _on_progress(frac: float, msg: str, done: int, total: int):
                _set_job(
                    job_id,
                    progress=round(float(frac), 4),
                    message=msg,
                    frames_done=done,
                    frames_total=total,
                )

            summary = run_video_pipeline(
                video_path=in_path,
                detector_path=detector_path,
                classifier_path=classifier_path,
                output_path=out_path,
                mode=mode,
                conf=float(conf),
                iou=float(iou),
                imgsz=int(imgsz),
                frame_step=max(1, int(frame_step)),
                max_frames=max(0, int(max_frames)),
                stat_alert_windows=max(1, int(stat_alert_windows)),
                progress_cb=_on_progress,
            )
            summary["output_url"] = f"/api/outputs/{summary['output_filename']}"
            summary["download_url"] = f"/api/outputs/{summary['output_filename']}?download=1"
            summary["report_url"] = f"/api/outputs/{report_path.name}?download=1"
            report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            _set_job(job_id, status="completed", progress=1.0, message="Done!", result=summary)
        except Exception as e:
            _set_job(job_id, status="failed", message=str(e), error=str(e))

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        return JSONResponse(job)


@app.get("/api/outputs/{filename}")
def get_output(filename: str, download: int = 0):
    safe_name = Path(filename).name
    path = OUTPUTS_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Output file not found.")
    media_type = "video/mp4" if path.suffix.lower() == ".mp4" else (
        "application/json" if path.suffix.lower() == ".json" else "image/jpeg"
    )
    if download:
        return FileResponse(path, media_type=media_type, filename=safe_name)
    return FileResponse(path, media_type=media_type)


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
