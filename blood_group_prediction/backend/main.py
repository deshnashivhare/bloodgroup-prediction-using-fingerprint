"""
FastAPI Application Entry Point.
Serves REST API endpoints and static frontend single-page application.
"""

from pathlib import Path
from typing import Optional
import io

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

from backend.config import (
    STATIC_DIR,
    TEMPLATES_DIR,
    FRONTEND_DIR,
    MODELS_DIR,
    DATASET_DIR,
)
from backend.schemas import (
    PredictionResponse,
    HealthStatus,
    DatasetStatsResponse,
)
from backend.services.model_service import model_service
from backend.services.dataset_service import dataset_service

app = FastAPI(
    title="Blood Group Prediction Using Fingerprints API",
    description="Academic Research Prototype for Computational Dermatoglyphics & Blood Group Estimation",
    version="1.0.0",
)

# Enable CORS for local development and multi-port frontend setups
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static assets
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

if FRONTEND_DIR.exists():
    app.mount("/frontend", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend")


@app.get("/", response_class=FileResponse)
async def serve_index():
    """Serves the main single-page web application."""
    index_path = TEMPLATES_DIR / "index.html"
    if not index_path.exists():
        index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)


@app.get("/api/health", response_model=HealthStatus)
async def health_check():
    """Returns system status and model availability."""
    models_status = {
        "baseline_random_forest_abo": (MODELS_DIR / "baseline_random_forest_abo.joblib").exists(),
        "baseline_random_forest_8class": (MODELS_DIR / "baseline_random_forest_8class.joblib").exists(),
        "cnn_abo": (MODELS_DIR / "cnn_abo.pt").exists(),
        "cnn_8class": (MODELS_DIR / "cnn_8class.pt").exists(),
    }
    return HealthStatus(
        status="healthy",
        models_available=models_status,
        dataset_available=DATASET_DIR.exists(),
        version="1.0.0",
    )


@app.post("/api/predict", response_model=PredictionResponse)
async def predict_fingerprint(
    file: UploadFile = File(...),
    model_type: str = Form("cnn"),
    target_type: str = Form("abo"),
):
    """
    Accepts an uploaded fingerprint scan and returns:
    - Predicted blood group & estimated confidence
    - Class probability distribution
    - Base64 preprocessed stages (Raw, Grayscale, CLAHE)
    - Latency and academic disclaimer
    """
    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        result = model_service.predict(
            image_bytes=content,
            model_type=model_type,
            target_type=target_type,
        )
        return PredictionResponse(success=True, **result)

    except ValueError as val_err:
        raise HTTPException(status_code=422, detail=str(val_err))
    except FileNotFoundError as fnf_err:
        raise HTTPException(status_code=404, detail=str(fnf_err))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(exc)}")


@app.get("/api/samples")
async def get_dataset_samples(limit_per_class: int = Query(3, ge=1, le=10)):
    """Returns a curated list of sample fingerprint images across all blood groups."""
    samples = dataset_service.get_samples(samples_per_class=limit_per_class)
    return {"samples": samples}


@app.get("/api/sample-image/{blood_group}/{filename}")
async def serve_sample_image(blood_group: str, filename: str):
    """Streams a sample image file from the dataset."""
    img_path = dataset_service.get_sample_image_path(blood_group, filename)
    if not img_path:
        raise HTTPException(status_code=404, detail="Sample image not found.")
    
    media_type = "image/bmp" if filename.lower().endswith(".bmp") else "image/png"
    return FileResponse(img_path, media_type=media_type)


@app.get("/api/dataset/stats", response_model=DatasetStatsResponse)
async def get_dataset_statistics():
    """Returns image counts and class distribution across categories."""
    stats = dataset_service.get_dataset_stats()
    return DatasetStatsResponse(**stats)


@app.get("/api/benchmarks")
async def get_benchmark_results():
    """Returns comparative benchmark evaluations from held-out test experiments."""
    return dataset_service.get_benchmarks()
