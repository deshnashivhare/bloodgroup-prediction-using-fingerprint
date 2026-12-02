"""
Evaluation Metrics, Plotting, and Visualization Utilities.
Generates confusion matrices, ROC/PR curves, training history plots, and benchmark tables.
"""

import os
import tempfile
from pathlib import Path
from typing import List, Dict, Any, Optional

# Set non-standard writable mpl config dir before importing matplotlib
os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib_cache")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

from src.config import OUTPUTS_DIR


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    title: str = "Confusion Matrix",
    save_filename: str = "confusion_matrix.png",
) -> Path:
    """
    Plots a publication-quality confusion matrix with raw counts and percentages.
    """
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype("float") / (cm.sum(axis=1)[:, np.newaxis] + 1e-12)

    fig, ax = plt.subplots(figsize=(8, 7), dpi=300)
    cax = ax.matshow(cm_norm, cmap=plt.cm.Blues, alpha=0.85)
    plt.colorbar(cax, fraction=0.046, pad=0.04)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            pct = cm_norm[i, j] * 100
            text_color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(
                j, i, f"{val}\n({pct:.1f}%)",
                ha="center", va="center",
                color=text_color, fontsize=10, fontweight="medium"
            )

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="left", fontsize=10)
    ax.set_yticklabels(class_names, fontsize=10)
    ax.set_xlabel("Predicted Blood Group", fontsize=12, labelpad=10)
    ax.set_ylabel("True Ground-Truth Blood Group", fontsize=12, labelpad=10)
    ax.set_title(title, fontsize=14, pad=20, fontweight="bold")
    plt.tight_layout()

    out_path = OUTPUTS_DIR / save_filename
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_training_history(
    history: Dict[str, List[float]],
    title_prefix: str = "CNN",
    save_filename: str = "training_curves.png",
) -> Path:
    """
    Plots Train vs Validation Loss and Accuracy learning curves across training epochs.
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    # Loss plot
    ax1.plot(epochs, history["train_loss"], "b-o", label="Train Loss", linewidth=2)
    ax1.plot(epochs, history["val_loss"], "r--s", label="Validation Loss", linewidth=2)
    ax1.set_title(f"{title_prefix} - Loss Curve", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Cross-Entropy Loss", fontsize=11)
    ax1.legend(loc="upper right", frameon=True)
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Accuracy plot
    ax2.plot(epochs, history["train_acc"], "b-o", label="Train Accuracy", linewidth=2)
    ax2.plot(epochs, history["val_acc"], "g--s", label="Validation Accuracy", linewidth=2)
    ax2.set_title(f"{title_prefix} - Accuracy Curve", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Accuracy", fontsize=11)
    ax2.legend(loc="lower right", frameon=True)
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    out_path = OUTPUTS_DIR / save_filename
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_class_distribution(
    df: pd.DataFrame,
    class_col: str = "class_abo",
    title: str = "Blood Group Dataset Distribution",
    save_filename: str = "class_distribution.png",
) -> Path:
    """
    Plots the count of images per blood group class.
    """
    counts = df[class_col].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    bars = ax.bar(counts.index, counts.values, color="#1f77b4", edgecolor="black", alpha=0.85)

    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_title(title, fontsize=13, fontweight="bold", pad=15)
    ax.set_xlabel("Blood Group Category", fontsize=11)
    ax.set_ylabel("Number of Fingerprint Samples", fontsize=11)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()

    out_path = OUTPUTS_DIR / save_filename
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def format_metrics_table(results_list: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Formats a comparison table across multiple models.
    """
    rows = []
    for res in results_list:
        rows.append({
            "Model Name": res.get("model_name", "Unknown"),
            "Target Type": res.get("target_type", "ABO"),
            "Accuracy (%)": f"{res.get('accuracy', 0.0) * 100:.2f}%",
            "Balanced Acc (%)": f"{res.get('balanced_accuracy', 0.0) * 100:.2f}%",
            "Macro F1": f"{res.get('macro_f1', 0.0):.4f}",
            "Latency (ms/sample)": f"{res.get('latency_ms', 0.0):.2f} ms",
        })
    return pd.DataFrame(rows)
