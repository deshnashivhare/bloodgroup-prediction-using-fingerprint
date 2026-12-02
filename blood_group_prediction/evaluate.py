"""
Benchmarking and Comparative Evaluation Script.
Evaluates and contrasts Dummy Majority-Class, Random Forest Baseline, and Deep Learning CNN.
Generates comparative metrics table and exports results to CSV and Markdown.
"""

import argparse
import sys
import time
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import MODELS_DIR, OUTPUTS_DIR
from src.dataset_loader import scan_dataset_directory, split_dataset, extract_features_for_df, FingerprintDataset
from src.baseline_model import BaselineClassifier
from src.cnn_model import CNNTrainer
from src.metrics_utils import format_metrics_table


def main():
    parser = argparse.ArgumentParser(description="Run comprehensive comparative benchmark.")
    parser.add_argument("--target", type=str, default="abo", choices=["abo", "8class"],
                        help="Target mode: 'abo' (4 classes) or '8class' (8 classes)")
    parser.add_argument("--sample_size", type=int, default=None,
                        help="Optional subsample size for rapid benchmarking")
    args = parser.parse_args()

    print("=" * 80)
    print("BLOOD GROUP PREDICTION USING FINGERPRINTS - COMPREHENSIVE BENCHMARK")
    print(f"Target Classification: {args.target.upper()}")
    print("=" * 80)

    # 1. Prepare Data
    print("\nScanning dataset and preparing held-out test split...")
    df = scan_dataset_directory()
    if args.sample_size and args.sample_size < len(df):
        df = df.sample(n=args.sample_size, random_state=42).reset_index(drop=True)

    train_df, val_df, test_df = split_dataset(df, target_type=args.target)
    print(f"Evaluating across {len(test_df)} held-out test samples...")

    benchmark_records = []

    # -------------------------------------------------------------
    # Model 1: Dummy Majority-Class Reference (SRS Baseline)
    # -------------------------------------------------------------
    print("\n[1/3] Evaluating Majority-Class Baseline...")
    dummy = BaselineClassifier(classifier_type="dummy", target_type=args.target)
    dummy_train_labels = train_df["label_abo" if args.target == "abo" else "label_8"].values
    dummy.fit(np.zeros((len(dummy_train_labels), 1)), dummy_train_labels)

    dummy_test_labels = test_df["label_abo" if args.target == "abo" else "label_8"].values
    t0 = time.time()
    dummy_res = dummy.evaluate(np.zeros((len(dummy_test_labels), 1)), dummy_test_labels)
    latency_dummy = ((time.time() - t0) / len(dummy_test_labels)) * 1000

    benchmark_records.append({
        "model_name": "Majority-Class Reference (Dummy)",
        "target_type": args.target.upper(),
        "accuracy": dummy_res["accuracy"],
        "balanced_accuracy": dummy_res["balanced_accuracy"],
        "macro_f1": dummy_res["macro_f1"],
        "latency_ms": latency_dummy,
    })

    # -------------------------------------------------------------
    # Model 2: Random Forest (HOG + Texture)
    # -------------------------------------------------------------
    print("\n[2/3] Checking for trained Random Forest model...")
    rf_model_path = MODELS_DIR / f"baseline_random_forest_{args.target}.joblib"
    if rf_model_path.exists():
        rf = BaselineClassifier.load(rf_model_path)
        print("Loaded trained Random Forest checkpoint.")
    else:
        print("Trained model not found. Training Random Forest baseline now...")
        X_train, y_train = extract_features_for_df(train_df, target_type=args.target, desc="Train HOG")
        rf = BaselineClassifier(classifier_type="random_forest", target_type=args.target)
        rf.fit(X_train, y_train)
        rf.save(rf_model_path)

    print("Evaluating Random Forest on test set...")
    X_test, y_test = extract_features_for_df(test_df, target_type=args.target, desc="Test HOG")
    t0 = time.time()
    rf_res = rf.evaluate(X_test, y_test)
    latency_rf = ((time.time() - t0) / len(y_test)) * 1000

    benchmark_records.append({
        "model_name": "Random Forest (HOG + Texture)",
        "target_type": args.target.upper(),
        "accuracy": rf_res["accuracy"],
        "balanced_accuracy": rf_res["balanced_accuracy"],
        "macro_f1": rf_res["macro_f1"],
        "latency_ms": latency_rf,
    })

    # -------------------------------------------------------------
    # Model 3: Deep Learning CNN (FingerprintCNN)
    # -------------------------------------------------------------
    print("\n[3/3] Checking for trained FingerprintCNN model...")
    cnn_path = MODELS_DIR / f"cnn_{args.target}.pt"
    if cnn_path.exists():
        cnn_trainer = CNNTrainer.load(cnn_path)
        print("Loaded trained FingerprintCNN checkpoint.")
        test_dataset = FingerprintDataset(test_df, target_type=args.target, augment=False)
        test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
        cnn_res = cnn_trainer.evaluate(test_loader)

        benchmark_records.append({
            "model_name": "FingerprintCNN (Deep Learning)",
            "target_type": args.target.upper(),
            "accuracy": cnn_res["accuracy"],
            "balanced_accuracy": cnn_res["balanced_accuracy"],
            "macro_f1": cnn_res["macro_f1"],
            "latency_ms": cnn_res["latency_ms"],
        })
    else:
        print(f"Notice: FingerprintCNN checkpoint not found at {cnn_path}.")
        print("Run 'python train_deep_learning.py' to train the deep learning model.")

    # -------------------------------------------------------------
    # Format and Display Benchmark Results
    # -------------------------------------------------------------
    summary_df = format_metrics_table(benchmark_records)
    print("\n" + "=" * 80)
    print("FINAL BENCHMARK COMPARISON TABLE")
    print("=" * 80)
    print(summary_df.to_string(index=False))
    print("=" * 80)

    # Save to CSV
    csv_out = OUTPUTS_DIR / f"benchmark_comparison_{args.target}.csv"
    summary_df.to_csv(csv_out, index=False)
    print(f"\nSaved benchmark comparison table to: {csv_out}")


if __name__ == "__main__":
    main()
