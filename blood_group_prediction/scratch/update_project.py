"""
Helper script to upgrade D:/major project1/bloodgroup_fingerprint
with an advanced FastAPI backend, pure OpenCV feature extractor, and modern frontend.
"""

from pathlib import Path
import os
import shutil

TARGET_ROOT = Path(r"D:\major project1\bloodgroup_fingerprint")

# 1. Update config.py
config_code = '''"""Central settings for Blood Group Prediction System.
Automatically resolves dataset path from local directory or environment variable.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Auto-detect local dataset path across common locations
CANDIDATE_DIRS = [
    Path(r"D:\\major project1\\blood group dataset major\\datasets"),
    ROOT.parent / "blood group dataset major" / "datasets",
    ROOT / "dataset" / "datasets",
    Path(r"C:\\Users\\INDIAN\\.gemini\\antigravity\\scratch\\blood_group_prediction\\dataset\\datasets"),
    Path(os.environ.get("BG_DATA_DIR", ""))
]

DATA_DIR = next((d for d in CANDIDATE_DIRS if d.exists() and d.is_dir()), ROOT.parent / "blood group dataset major" / "datasets")

ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)

IMG_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
IMG_SIZE = 128
SEED = 42

CLASSES_8 = ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]
CLASSES_ABO = ["A", "B", "AB", "O"]

MAP_8_TO_ABO = {
    "A+": "A", "A-": "A",
    "B+": "B", "B-": "B",
    "AB+": "AB", "AB-": "AB",
    "O+": "O", "O-": "O"
}
'''
with open(TARGET_ROOT / "config.py", "w", encoding="utf-8") as f:
    f.write(config_code)
print("Updated config.py")

# 2. Update src/features.py (Pure OpenCV + NumPy, no skimage dependency!)
features_code = '''"""Handcrafted features for the classical-ML track: Vectorized HOG + Texture + Ridge density.
Pure OpenCV and NumPy implementation with zero dependency on scikit-image.
"""
import cv2
import numpy as np


def compute_fast_hog(gray, cell_size=(16, 16), n_bins=9):
    """Vectorized Histogram of Oriented Gradients (HOG) extractor."""
    if gray.dtype != np.float32:
        gray = gray.astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=1)
    mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    angle = angle % 180.0

    h, w = gray.shape[:2]
    ch, cw = cell_size
    n_cells_y = h // ch
    n_cells_x = w // cw

    bin_width = 180.0 / n_bins
    bin_idx = (angle / bin_width).astype(int)
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    hist = np.zeros((n_cells_y, n_cells_x, n_bins), dtype=np.float32)
    for cy in range(n_cells_y):
        for cx in range(n_cells_x):
            c_mag = mag[cy * ch:(cy + 1) * ch, cx * cw:(cx + 1) * cw]
            c_bin = bin_idx[cy * ch:(cy + 1) * ch, cx * cw:(cx + 1) * cw]
            for b in range(n_bins):
                hist[cy, cx, b] = np.sum(c_mag[c_bin == b])

    # 2x2 Cell Block Normalization (L2-Hys)
    eps = 1e-6
    block_feats = []
    for by in range(n_cells_y - 1):
        for bx in range(n_cells_x - 1):
            block = hist[by:by + 2, bx:bx + 2, :].flatten()
            norm = np.sqrt(np.sum(block ** 2) + eps)
            block = np.minimum(block / norm, 0.2)
            block = block / np.sqrt(np.sum(block ** 2) + eps)
            block_feats.append(block)

    return np.concatenate(block_feats)


def extract_features(img):
    """img: uint8 grayscale (preprocessed). Returns 1-D float32 vector."""
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 1. Fast HOG (1764 dimensions for 128x128)
    h = compute_fast_hog(img)
    
    # 2. Local texture statistics (Hu Moments, log-transformed)
    moments = cv2.moments(img)
    hu = cv2.HuMoments(moments).flatten()
    hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
    
    # 3. Ridge density via Otsu binarization
    _, bw = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ridge_density = float((bw == 0).mean())
    
    # 4. Intensity mean & std
    mean_val = float(img.mean() / 255.0)
    std_val = float(img.std() / 255.0)
    
    return np.concatenate([h, hu_log, [ridge_density, mean_val, std_val]]).astype(np.float32)


def extract_batch(images):
    return np.stack([extract_features(im) for im in images])
'''
with open(TARGET_ROOT / "src" / "features.py", "w", encoding="utf-8") as f:
    f.write(features_code)
print("Updated src/features.py")

# 3. Copy trained PyTorch CNN checkpoint into artifacts/ if available
src_cnn_pt = Path(r"C:\Users\INDIAN\.gemini\antigravity\scratch\blood_group_prediction\models\cnn_abo.pt")
dst_cnn_pt = TARGET_ROOT / "artifacts" / "cnn.pt"
if src_cnn_pt.exists():
    shutil.copy(src_cnn_pt, dst_cnn_pt)
    print("Copied cnn_abo.pt to artifacts/cnn.pt")
