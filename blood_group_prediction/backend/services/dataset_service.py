"""
Dataset exploration, statistics, and sample retrieval service.
"""

from pathlib import Path
from typing import Dict, List, Any, Optional
import os
import pandas as pd

from backend.config import DATASET_DIR, OUTPUTS_DIR, CLASSES_8, CLASSES_ABO


class DatasetService:
    """Provides dataset statistics, sample images, and benchmark evaluations."""

    def __init__(self):
        self._samples_cache: Optional[List[Dict[str, Any]]] = None

    def get_samples(self, samples_per_class: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieves representative sample fingerprint images across all blood groups.
        """
        if self._samples_cache is not None:
            return self._samples_cache

        samples = []
        if not DATASET_DIR.exists():
            return samples

        for folder in sorted(DATASET_DIR.iterdir()):
            if folder.is_dir() and folder.name in CLASSES_8:
                class_name = folder.name
                count = 0
                for file_path in sorted(folder.glob("*.BMP")):
                    samples.append({
                        "blood_group": class_name,
                        "filename": file_path.name,
                        "url": f"/api/sample-image/{class_name}/{file_path.name}",
                        "absolute_path": str(file_path.resolve()),
                    })
                    count += 1
                    if count >= samples_per_class:
                        break

        self._samples_cache = samples
        return samples

    def get_sample_image_path(self, blood_group: str, filename: str) -> Optional[Path]:
        """Returns the local file path for a requested sample image."""
        target_path = DATASET_DIR / blood_group / filename
        if target_path.exists() and target_path.is_file():
            return target_path
        return None

    def get_dataset_stats(self) -> Dict[str, Any]:
        """
        Scans dataset directory and computes counts for 8-class and ABO 4-class.
        """
        counts_8: Dict[str, int] = {c: 0 for c in CLASSES_8}
        counts_abo: Dict[str, int] = {c: 0 for c in CLASSES_ABO}

        if DATASET_DIR.exists():
            for folder in DATASET_DIR.iterdir():
                if folder.is_dir() and folder.name in counts_8:
                    c8 = folder.name
                    # Fast count of BMP/images
                    file_count = sum(1 for f in folder.iterdir() if f.suffix.lower() in ('.bmp', '.png', '.jpg'))
                    counts_8[c8] = file_count
                    abo_key = c8.replace("+", "").replace("-", "")
                    if abo_key in counts_abo:
                        counts_abo[abo_key] += file_count

        total_images = sum(counts_8.values())
        return {
            "total_images": total_images,
            "classes_8": counts_8,
            "classes_abo": counts_abo,
        }

    def get_benchmarks(self) -> Dict[str, List[Dict[str, Any]]]:
        """
        Reads generated benchmark CSVs from outputs directory.
        """
        benchmarks = {"abo": [], "8class": []}

        for target in ("abo", "8class"):
            csv_path = OUTPUTS_DIR / f"benchmark_comparison_{target}.csv"
            if csv_path.exists():
                try:
                    df = pd.read_csv(csv_path)
                    records = []
                    for _, row in df.iterrows():
                        records.append({
                            "model_name": str(row.get("Model Name", "Unknown")),
                            "target_type": str(row.get("Target Type", target.upper())),
                            "accuracy": str(row.get("Accuracy (%)", "N/A")),
                            "balanced_acc": str(row.get("Balanced Acc (%)", "N/A")),
                            "macro_f1": str(row.get("Macro F1", "N/A")),
                            "latency": str(row.get("Latency (ms/sample)", "N/A")),
                        })
                    benchmarks[target] = records
                except Exception as e:
                    print(f"Error reading benchmark CSV {csv_path}: {e}")

        return benchmarks


dataset_service = DatasetService()
