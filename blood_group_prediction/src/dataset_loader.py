"""
Dataset Ingestion, Parsing, and PyTorch / Scikit-Learn Data Preparation.
Handles cluster format, ABO (4-class) vs ABO+Rh (8-class) mappings, and stratified splitting.
"""

import re
from pathlib import Path
from typing import Tuple, Optional, Dict, Any, List

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.config import (
    DATASET_DIR,
    IMAGE_SIZE,
    CLASSES_8,
    CLASSES_ABO,
    CLASS_TO_IDX_8,
    CLASS_TO_IDX_ABO,
    MAP_8_TO_ABO,
    RANDOM_SEED,
    TEST_SPLIT,
    VAL_SPLIT,
)
from src.preprocessing import preprocess_pipeline, extract_multiscale_features


def scan_dataset_directory(data_dir: Path = DATASET_DIR) -> pd.DataFrame:
    """
    Scans the extracted dataset directory and parses:
    - File path
    - Blood group folder (8-class: A+, A-, etc.)
    - ABO blood group (4-class: A, B, AB, O)
    - Cluster prefix identifier (e.g. cluster_0, cluster_1)
    - Sample ID
    Uses an efficient single-pass directory scan to prevent duplication on Windows.
    """
    import os
    if not Path(data_dir).exists():
        raise FileNotFoundError(
            f"Dataset directory not found at {data_dir}. "
            "Please ensure dataset is extracted into dataset/datasets."
        )

    records = []
    seen_paths = set()
    valid_extensions = {".bmp", ".png", ".jpg", ".jpeg"}

    for root, _, filenames in os.walk(str(data_dir)):
        for filename in filenames:
            ext = os.path.splitext(filename)[1].lower()
            if ext not in valid_extensions:
                continue

            full_path = os.path.abspath(os.path.join(root, filename))
            if full_path in seen_paths:
                continue
            seen_paths.add(full_path)

            parent_folder = os.path.basename(root)

            # Validate parent folder belongs to known 8-classes
            if parent_folder in CLASS_TO_IDX_8:
                cls_8 = parent_folder
            else:
                cls_8 = None
                for c8 in CLASSES_8:
                    if c8 in str(full_path):
                        cls_8 = c8
                        break

            if cls_8 is None:
                continue

            # Map to ABO 4-class
            cls_abo = MAP_8_TO_ABO.get(cls_8, "Unknown")

            # Parse cluster prefix from filename: cluster_<cluster_id>_<sample_id>.BMP
            m = re.match(r"cluster_(\d+)_(\d+)", filename, re.IGNORECASE)
            if m:
                cluster_id = int(m.group(1))
                sample_id = int(m.group(2))
            else:
                cluster_id = CLASS_TO_IDX_8.get(cls_8, -1)
                sample_id = -1

            records.append({
                "filepath": full_path,
                "filename": filename,
                "class_8": cls_8,
                "label_8": CLASS_TO_IDX_8[cls_8],
                "class_abo": cls_abo,
                "label_abo": CLASS_TO_IDX_ABO[cls_abo],
                "cluster_id": cluster_id,
                "sample_id": sample_id,
            })

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError(f"No valid fingerprint images were found in {data_dir}.")
    
    return df


def split_dataset(
    df: pd.DataFrame,
    target_type: str = "abo",
    test_size: float = TEST_SPLIT,
    val_size: float = VAL_SPLIT,
    random_state: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Splits the dataset into Train, Validation, and Test partitions.
    Uses Stratified Sampling to preserve class distribution.
    """
    target_col = "label_abo" if target_type.lower() == "abo" else "label_8"

    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[target_col],
        random_state=random_state,
    )

    relative_val_size = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=relative_val_size,
        stratify=train_val_df[target_col],
        random_state=random_state,
    )

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def extract_features_for_df(
    df: pd.DataFrame,
    target_type: str = "abo",
    desc: str = "Extracting Features",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extracts multiscale HOG + texture features for traditional ML models (Random Forest, SVM).
    """
    target_col = "label_abo" if target_type.lower() == "abo" else "label_8"
    X_list = []
    y_list = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc=desc):
        try:
            # Preprocess image with CLAHE and resize
            preprocessed = preprocess_pipeline(row["filepath"], enhance_clahe=True, normalize=False)
            features = extract_multiscale_features(preprocessed)
            X_list.append(features)
            y_list.append(row[target_col])
        except Exception as e:
            print(f"Warning: Failed to process {row['filepath']}: {e}")
            continue

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int64)


# PyTorch Dataset Definition
try:
    import torch
    from torch.utils.data import Dataset

    class FingerprintDataset(Dataset):
        """
        PyTorch Dataset for fingerprint images with CLAHE enhancement and on-the-fly augmentation.
        """
        def __init__(
            self,
            df: pd.DataFrame,
            target_type: str = "abo",
            target_size: Tuple[int, int] = IMAGE_SIZE,
            augment: bool = False,
        ):
            self.df = df.reset_index(drop=True)
            self.target_col = "label_abo" if target_type.lower() == "abo" else "label_8"
            self.target_size = target_size
            self.augment = augment

        def __len__(self) -> int:
            return len(self.df)

        def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
            row = self.df.iloc[idx]
            img_path = row["filepath"]
            label = row[self.target_col]

            # Standard preprocessing (Resize -> CLAHE -> Normalization)
            img = preprocess_pipeline(
                img_path,
                target_size=self.target_size,
                enhance_clahe=True,
                normalize=True,
            )

            # Apply lightweight on-the-fly augmentation during training
            if self.augment:
                # 1. Random horizontal flip
                if np.random.rand() > 0.5:
                    img = np.fliplr(img).copy()
                # 2. Random slight rotation (+- 10 degrees)
                if np.random.rand() > 0.5:
                    angle = np.random.uniform(-10, 10)
                    h, w = img.shape[:2]
                    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
                    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

            # Convert to PyTorch Tensor: [Channels, Height, Width]
            tensor_img = torch.tensor(img, dtype=torch.float32).unsqueeze(0)  # Shape: [1, H, W]
            tensor_label = torch.tensor(label, dtype=torch.long)

            return tensor_img, tensor_label

except ImportError:
    FingerprintDataset = None
