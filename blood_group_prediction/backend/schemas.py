"""
Pydantic Schemas for API Request and Response Payloads.
"""

from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field


class PreprocessedImages(BaseModel):
    raw_base64: str
    grayscale_base64: str
    clahe_base64: str


class PredictionResponse(BaseModel):
    success: bool = True
    predicted_class: str
    predicted_idx: int
    confidence: float
    confidence_pct: str
    probabilities: Dict[str, float]
    latency_ms: float
    model_name: str
    target_type: str
    images: PreprocessedImages
    disclaimer: str


class SampleImageInfo(BaseModel):
    blood_group: str
    filename: str
    url: str


class DatasetStatsResponse(BaseModel):
    total_images: int
    classes_8: Dict[str, int]
    classes_abo: Dict[str, int]


class BenchmarkRecord(BaseModel):
    model_name: str
    target_type: str
    accuracy: str
    balanced_acc: str
    macro_f1: str
    latency: str


class HealthStatus(BaseModel):
    status: str
    models_available: Dict[str, bool]
    dataset_available: bool
    version: str
