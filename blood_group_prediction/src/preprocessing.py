"""
Preprocessing and Feature Extraction Pipeline for Fingerprint Images.
Includes CLAHE contrast enhancement, resizing, normalization, and HOG/texture feature extraction.
"""

from typing import Union, Tuple, Optional
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

from src.config import (
    IMAGE_SIZE,
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID_SIZE,
    HOG_ORIENTATIONS,
)


def load_raw_image(image_input: Union[str, Path, np.ndarray, Image.Image]) -> np.ndarray:
    """
    Load an image from various input types and return a numpy array (uint8).
    """
    if isinstance(image_input, (str, Path)):
        img = cv2.imread(str(image_input))
        if img is None:
            raise FileNotFoundError(f"Could not read image file at: {image_input}")
        return img
    elif isinstance(image_input, Image.Image):
        arr = np.array(image_input)
        if len(arr.shape) == 3 and arr.shape[2] == 3:
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        return arr
    elif isinstance(image_input, np.ndarray):
        return image_input
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}")


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """
    Ensure the image is a single-channel 8-bit grayscale image.
    """
    if len(img.shape) == 3:
        if img.shape[2] == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        elif img.shape[2] == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        elif img.shape[2] == 1:
            return img.squeeze(-1)
    return img


def apply_clahe(
    gray_img: np.ndarray,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    tile_grid_size: Tuple[int, int] = CLAHE_TILE_GRID_SIZE,
) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)
    to enhance fingerprint ridge patterns and minutiae.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray_img)


def resize_image(
    img: np.ndarray,
    target_size: Tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    """
    Resize image to standardized width x height using area interpolation (optimal for fingerprint ridges).
    """
    return cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)


def preprocess_pipeline(
    image_input: Union[str, Path, np.ndarray, Image.Image],
    target_size: Tuple[int, int] = IMAGE_SIZE,
    enhance_clahe: bool = True,
    normalize: bool = True,
) -> np.ndarray:
    """
    Full standard preprocessing pipeline:
    1. Load image
    2. Convert to Grayscale
    3. Resize to target dimension
    4. Apply CLAHE contrast enhancement
    5. Optionally normalize to [0, 1] float32
    """
    raw = load_raw_image(image_input)
    gray = to_grayscale(raw)
    resized = resize_image(gray, target_size)
    
    if enhance_clahe:
        enhanced = apply_clahe(resized)
    else:
        enhanced = resized
        
    if normalize:
        return enhanced.astype(np.float32) / 255.0
    return enhanced


def validate_fingerprint_image(
    image_input: Union[str, Path, np.ndarray, Image.Image],
) -> Tuple[bool, str, dict]:
    """
    Validate whether an image looks like a genuine monochrome fingerprint ridge impression
    rather than a natural color/grayscale photograph, UI screenshot, noise, or blank image.

    Returns:
        (is_valid, message, metrics_dict)
    """
    try:
        if isinstance(image_input, Image.Image):
            arr = np.array(image_input)
        elif isinstance(image_input, np.ndarray):
            arr = image_input
        else:
            arr = load_raw_image(image_input)
    except Exception as exc:
        return False, f"Could not read image: {exc}", {}

    if arr is None or arr.size == 0:
        return False, "Image is empty or unreadable.", {}

    # 1. Color saturation check: real fingerprint scans are grayscale/monochrome
    mean_sat = 0.0
    high_sat_frac = 0.0
    if len(arr.shape) == 3 and arr.shape[2] >= 3:
        rgb_or_bgr = arr[:, :, :3]
        hsv = cv2.cvtColor(rgb_or_bgr.astype(np.uint8), cv2.COLOR_BGR2HSV)
        mean_sat = float(np.mean(hsv[:, :, 1]))
        high_sat_frac = float(np.mean(hsv[:, :, 1] > 60))
        if mean_sat > 20.0 or high_sat_frac > 0.05:
            return (
                False,
                "Rejected: Image contains color photographic content rather than a monochrome fingerprint scan.",
                {"mean_saturation": mean_sat, "high_sat_fraction": high_sat_frac},
            )

    gray = to_grayscale(arr)
    if gray.size == 0 or float(np.std(gray)) < 8.0:
        return (
            False,
            "Rejected: Image is blank or lacks sufficient ridge contrast.",
            {"std": float(np.std(gray)) if gray.size else 0.0},
        )

    # 2. High-pass ridge structure, orientation coherence & spatial frequency check
    g128 = resize_image(gray, IMAGE_SIZE)
    g128_f = g128.astype(np.float32)
    blur = cv2.GaussianBlur(g128_f, (15, 15), 3.0)
    hp = g128_f - blur

    gx = cv2.Sobel(hp, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(hp, cv2.CV_32F, 0, 1, ksize=3)

    cohs = []
    thetas = []
    for y in range(0, IMAGE_SIZE[1], 16):
        for x in range(0, IMAGE_SIZE[0], 16):
            patch = hp[y:y + 16, x:x + 16]
            if float(np.std(patch)) > 8.0:
                bx = gx[y:y + 16, x:x + 16]
                by = gy[y:y + 16, x:x + 16]
                gxx = float(np.sum(bx * bx))
                gyy = float(np.sum(by * by))
                gxy = float(np.sum(bx * by))
                denom = gxx + gyy + 1e-6
                coh = float(np.sqrt((gxx - gyy) ** 2 + 4.0 * (gxy ** 2)) / denom)
                cohs.append(coh)
                thetas.append(0.5 * np.arctan2(2.0 * gxy, gxx - gyy))

    active_frac = len(cohs) / 64.0
    mean_coh = float(np.mean(cohs)) if cohs else 0.0
    p75_coh = float(np.percentile(cohs, 75)) if cohs else 0.0

    if len(thetas) >= 4:
        ang2 = 2.0 * np.array(thetas)
        resultant = float(np.hypot(np.mean(np.cos(ang2)), np.mean(np.sin(ang2))))
        ori_diversity = 1.0 - resultant
    else:
        ori_diversity = 0.0

    # 3. 2D FFT radial frequency distribution (ridge spacing vs smooth photo/noise)
    fft_shift = np.fft.fftshift(np.fft.fft2(g128_f - np.mean(g128_f)))
    power = np.abs(fft_shift) ** 2
    yy, xx = np.ogrid[:IMAGE_SIZE[1], :IMAGE_SIZE[0]]
    rr = np.sqrt((yy - IMAGE_SIZE[1] / 2.0) ** 2 + (xx - IMAGE_SIZE[0] / 2.0) ** 2)
    ac_energy = float(np.sum(power[rr >= 2])) + 1e-6
    low_ratio = float(np.sum(power[(rr >= 2) & (rr < 8)]) / ac_energy)
    mid_ratio = float(np.sum(power[(rr >= 8) & (rr <= 36)]) / ac_energy)
    high_ratio = float(np.sum(power[rr > 36]) / ac_energy)
    mid_to_low = mid_ratio / (low_ratio + 1e-6)

    metrics = {
        "mean_saturation": round(mean_sat, 2),
        "active_ridge_coverage": round(active_frac, 3),
        "mean_ridge_coherence": round(mean_coh, 3),
        "p75_ridge_coherence": round(p75_coh, 3),
        "orientation_diversity": round(ori_diversity, 3),
        "mid_to_low_freq_ratio": round(mid_to_low, 3),
        "high_freq_ratio": round(high_ratio, 3),
    }

    if active_frac < 0.72:
        return (
            False,
            "Rejected: Image does not contain sufficient fingerprint ridge coverage across the frame.",
            metrics,
        )
    if mean_coh < 0.45 or p75_coh < 0.58:
        return (
            False,
            "Rejected: Local edge structure lacks coherent parallel fingerprint ridges (possible noise or non-fingerprint image).",
            metrics,
        )
    if ori_diversity < 0.15:
        return (
            False,
            "Rejected: Pattern is uniformly straight (e.g., stripes/bars) rather than curved fingerprint ridge flow.",
            metrics,
        )
    if high_ratio > 0.32 or low_ratio > 0.64 or mid_ratio < 0.22 or mid_to_low < 0.50:
        return (
            False,
            "Rejected: Spatial frequency profile does not match human fingerprint ridge spacing (possible photograph, text, or noise).",
            metrics,
        )

    return True, "Valid fingerprint ridge pattern detected.", metrics


def compute_hog_features(
    gray_image: np.ndarray,
    cell_size: Tuple[int, int] = (16, 16),
    n_bins: int = HOG_ORIENTATIONS,
) -> np.ndarray:
    """
    Fast, robust vectorized Histogram of Oriented Gradients (HOG) extractor.
    Uses Sobel gradient operators, angular binning [0, 180 deg], and L2-Hys block normalization.
    """
    if gray_image.dtype != np.float32:
        gray = gray_image.astype(np.float32)
    else:
        gray = gray_image

    if gray.shape[:2] != (IMAGE_SIZE[1], IMAGE_SIZE[0]):
        gray = cv2.resize(gray, IMAGE_SIZE, interpolation=cv2.INTER_AREA)

    # Compute horizontal and vertical gradients
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=1)
    mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    angle = angle % 180.0

    ch, cw = cell_size
    n_cells_y = gray.shape[0] // ch
    n_cells_x = gray.shape[1] // cw

    bin_width = 180.0 / n_bins
    bin_idx = np.clip((angle / bin_width).astype(int), 0, n_bins - 1)

    c_mag = (
        mag[:n_cells_y * ch, :n_cells_x * cw]
        .reshape(n_cells_y, ch, n_cells_x, cw)
        .transpose(0, 2, 1, 3)
        .reshape(n_cells_y, n_cells_x, ch * cw)
    )
    c_bin = (
        bin_idx[:n_cells_y * ch, :n_cells_x * cw]
        .reshape(n_cells_y, ch, n_cells_x, cw)
        .transpose(0, 2, 1, 3)
        .reshape(n_cells_y, n_cells_x, ch * cw)
    )

    hist = np.zeros((n_cells_y, n_cells_x, n_bins), dtype=np.float32)
    for b in range(n_bins):
        hist[:, :, b] = np.sum(c_mag * (c_bin == b), axis=2)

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


def extract_multiscale_features(gray_image: np.ndarray) -> np.ndarray:
    """
    Combines HOG features with statistical texture moments (Hu Moments, Mean, Std)
    for traditional ML classification (Random Forest, SVM).
    """
    if gray_image.dtype != np.uint8:
        if gray_image.max() <= 1.0:
            u8 = (gray_image * 255).astype(np.uint8)
        else:
            u8 = gray_image.astype(np.uint8)
    else:
        u8 = gray_image

    # 1. HOG features
    hog_vec = compute_hog_features(u8)

    # 2. Hu Moments (scale/rotation invariant ridge shape descriptors)
    moments = cv2.moments(u8)
    hu_moments = cv2.HuMoments(moments).flatten()
    # Log-transform Hu moments to prevent overflow/scale distortion
    hu_log = -np.sign(hu_moments) * np.log10(np.abs(hu_moments) + 1e-12)

    # 3. Statistical intensity descriptors
    mean_val = np.mean(u8) / 255.0
    std_val = np.std(u8) / 255.0
    stats = np.array([mean_val, std_val], dtype=np.float32)

    return np.hstack([hog_vec, hu_log.astype(np.float32), stats])
