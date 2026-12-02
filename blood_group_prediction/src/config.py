"""
Configuration module for Blood Group Prediction Using Fingerprints.
Defines directories, class mappings, hyperparameters, and experimental constants.
"""

from pathlib import Path

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset" / "datasets"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Create directories if they do not exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Image Preprocessing Settings
IMAGE_WIDTH = 128
IMAGE_HEIGHT = 128
IMAGE_SIZE = (IMAGE_WIDTH, IMAGE_HEIGHT)
CHANNELS = 1  # Grayscale for fingerprint ridge patterns

# CLAHE (Contrast Limited Adaptive Histogram Equalization) Parameters
CLAHE_CLIP_LIMIT = 2.5
CLAHE_TILE_GRID_SIZE = (8, 8)

# 8-Class Mapping (ABO + Rh Factor)
CLASSES_8 = ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]
CLASS_TO_IDX_8 = {cls_name: idx for idx, cls_name in enumerate(CLASSES_8)}
IDX_TO_CLASS_8 = {idx: cls_name for idx, cls_name in enumerate(CLASSES_8)}

# 4-Class Mapping (ABO Standard Classification)
CLASSES_ABO = ["A", "B", "AB", "O"]
CLASS_TO_IDX_ABO = {cls_name: idx for idx, cls_name in enumerate(CLASSES_ABO)}
IDX_TO_CLASS_ABO = {idx: cls_name for idx, cls_name in enumerate(CLASSES_ABO)}

# Mapping from 8-class folder/label to 4-class ABO label
MAP_8_TO_ABO = {
    "A+": "A",
    "A-": "A",
    "B+": "B",
    "B-": "B",
    "AB+": "AB",
    "AB-": "AB",
    "O+": "O",
    "O-": "O",
}

# Training & Evaluation Hyperparameters
RANDOM_SEED = 42
TEST_SPLIT = 0.15
VAL_SPLIT = 0.15
TRAIN_SPLIT = 0.70

BATCH_SIZE = 64
LEARNING_RATE = 1e-3
NUM_EPOCHS = 25
EARLY_STOPPING_PATIENCE = 6
WEIGHT_DECAY = 1e-4

# Baseline HOG Parameters
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)

# Medical Disclaimer Banner (SRS Requirement FR-17 / Section 5.2)
DISCLAIMER_TEXT = (
    "ACADEMIC RESEARCH PROTOTYPE ONLY: This software is developed for academic investigation "
    "at Medi-Caps University. Fingerprint pattern analysis is NOT an approved or clinically "
    "validated substitute for medical laboratory blood typing (antigen-antibody serological tests). "
    "Predictions must NEVER be used for blood transfusions, emergency clinical care, or medical decisions."
)
