"""
Backend configuration and path management.
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DATASET_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    CLASSES_8,
    CLASSES_ABO,
    DISCLAIMER_TEXT,
    IMAGE_SIZE,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
