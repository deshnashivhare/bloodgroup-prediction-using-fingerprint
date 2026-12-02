"""
Model loading, caching, and inference service.
"""

import time
import base64
import io
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

import cv2
import numpy as np
from PIL import Image

from backend.config import MODELS_DIR, DISCLAIMER_TEXT, IMAGE_SIZE
from src.preprocessing import (
    load_raw_image,
    to_grayscale,
    resize_image,
    apply_clahe,
    preprocess_pipeline,
)
from src.baseline_model import BaselineClassifier
from src.cnn_model import CNNTrainer


def ndarray_to_base64_png(arr: np.ndarray) -> str:
    """Converts a numpy image array (uint8 or float) to a PNG base64 data URI."""
    if arr.dtype != np.uint8:
        if arr.max() <= 1.0:
            arr_u8 = (arr * 255.0).astype(np.uint8)
        else:
            arr_u8 = arr.astype(np.uint8)
    else:
        arr_u8 = arr

    if len(arr_u8.shape) == 2:
        img = Image.fromarray(arr_u8, mode="L")
    elif len(arr_u8.shape) == 3 and arr_u8.shape[2] == 3:
        img = Image.fromarray(cv2.cvtColor(arr_u8, cv2.COLOR_BGR2RGB))
    else:
        img = Image.fromarray(arr_u8)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64_str = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64_str}"


class ModelService:
    """Manages loaded ML & CNN models in memory with lazy loading and caching."""

    def __init__(self):
        self._models: Dict[str, Any] = {}

    def get_model(self, model_type: str, target_type: str):
        """
        model_type: 'cnn' or 'random_forest'
        target_type: 'abo' or '8class'
        """
        key = f"{model_type.lower()}_{target_type.lower()}"
        if key in self._models:
            return self._models[key]

        if model_type.lower() == "cnn":
            ckpt_path = MODELS_DIR / f"cnn_{target_type.lower()}.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(
                    f"CNN model checkpoint not found at: {ckpt_path}. "
                    f"Please run 'python train_deep_learning.py --target {target_type.lower()}' first."
                )
            model = CNNTrainer.load(ckpt_path)
            self._models[key] = model
            return model

        elif model_type.lower() in ("random_forest", "rf", "baseline"):
            joblib_path = MODELS_DIR / f"baseline_random_forest_{target_type.lower()}.joblib"
            if not joblib_path.exists():
                raise FileNotFoundError(
                    f"Random Forest model checkpoint not found at: {joblib_path}. "
                    f"Please run 'python train_baseline.py --target {target_type.lower()}' first."
                )
            model = BaselineClassifier.load(joblib_path)
            self._models[key] = model
            return model

        else:
            raise ValueError(f"Unknown model type '{model_type}'. Choose 'cnn' or 'random_forest'.")

    def predict(
        self,
        image_bytes: bytes,
        model_type: str = "cnn",
        target_type: str = "abo",
    ) -> Dict[str, Any]:
        """
        Executes end-to-end inference on uploaded image bytes:
        1. Decodes and checks image validity (FR-16)
        2. Applies preprocessing (Grayscale, 128x128 Resizing, CLAHE)
        3. Encodes intermediate stages to base64 for interactive inspection
        4. Runs inference and records latency
        """
        # Decode image
        np_arr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img is None:
            # Fallback to PIL
            try:
                pil_img = Image.open(io.BytesIO(image_bytes))
                img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            except Exception:
                raise ValueError("Could not decode image. Supported formats: .BMP, .PNG, .JPG, .JPEG.")

        # Input validation for unreadable or blank image (FR-04, FR-16)
        gray = to_grayscale(img)
        if gray.size == 0 or np.std(gray) < 2.0:
            raise ValueError(
                "Image appears blank, corrupted, or lacks sufficient ridge pattern contrast. "
                "(SRS Requirement FR-16: Reject unreadable inputs)."
            )

        # Preprocessing stages for inspection
        resized_gray = resize_image(gray, IMAGE_SIZE)
        clahe_enhanced = apply_clahe(resized_gray)

        raw_b64 = ndarray_to_base64_png(img)
        gray_b64 = ndarray_to_base64_png(resized_gray)
        clahe_b64 = ndarray_to_base64_png(clahe_enhanced)

        # Load model and run inference
        t0 = time.time()
        model = self.get_model(model_type, target_type)
        res = model.predict_single_image(img)
        latency_ms = (time.time() - t0) * 1000

        pred_class = res["predicted_class"]
        confidence = float(res["confidence"])
        probabilities = {k: float(v) for k, v in res["probabilities"].items()}

        return {
            "predicted_class": pred_class,
            "predicted_idx": res.get("predicted_idx", 0),
            "confidence": confidence,
            "confidence_pct": f"{confidence * 100:.2f}%",
            "probabilities": probabilities,
            "latency_ms": round(latency_ms, 2),
            "model_name": "FingerprintCNN" if model_type.lower() == "cnn" else "Random Forest (HOG+Texture)",
            "target_type": target_type.upper(),
            "images": {
                "raw_base64": raw_b64,
                "grayscale_base64": gray_b64,
                "clahe_base64": clahe_b64,
            },
            "disclaimer": DISCLAIMER_TEXT,
        }


# Global instance
model_service = ModelService()
