"""
Training and Evaluation Script for Baseline Machine Learning Models.
Supports Random Forest, SVM, and Dummy Majority-Class Baseline.
"""

import argparse
import sys
import time
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import OUTPUTS_DIR, MODELS_DIR
from src.dataset_loader import scan_dataset_directory, split_dataset, extract_features_for_df
from src.baseline_model import BaselineClassifier
from src.metrics_utils import plot_confusion_matrix, plot_class_distribution


def main():
    parser = argparse.ArgumentParser(description="Train baseline ML classifier for blood group prediction.")
    parser.add_argument("--model", type=str, default="random_forest", choices=["random_forest", "svm", "dummy"],
                        help="Baseline model type (default: random_forest)")
    parser.add_argument("--target", type=str, default="abo", choices=["abo", "8class"],
                        help="Target classification mode: 'abo' (4 classes) or '8class' (8 classes, ABO+Rh)")
    parser.add_argument("--sample_size", type=int, default=None,
                        help="Optional subsample size for quick experimentation")
    args = parser.parse_args()

    print("=" * 70)
    print("BLOOD GROUP PREDICTION USING FINGERPRINTS - BASELINE ML PIPELINE")
    print(f"Model Type: {args.model.upper()} | Target Mode: {args.target.upper()}")
    print("=" * 70)

    # 1. Ingest Dataset
    print("\n[Step 1/5] Ingesting and validating dataset...")
    df = scan_dataset_directory()
    print(f"Total valid fingerprint images discovered: {len(df)}")
    target_col = "class_abo" if args.target == "abo" else "class_8"
    print("\nClass distribution:")
    print(df[target_col].value_counts().to_string())

    # Save class distribution plot
    dist_plot = plot_class_distribution(
        df,
        class_col=target_col,
        title=f"Dataset Distribution ({args.target.upper()})",
        save_filename=f"dataset_distribution_{args.target}.png",
    )
    print(f"Saved distribution plot to: {dist_plot}")

    if args.sample_size and args.sample_size < len(df):
        print(f"\nSubsampling dataset to {args.sample_size} samples for rapid execution...")
        df = df.sample(n=args.sample_size, random_state=42, weights=None).reset_index(drop=True)

    # 2. Stratified Data Splitting
    print("\n[Step 2/5] Creating Stratified Train / Validation / Test splits...")
    train_df, val_df, test_df = split_dataset(df, target_type=args.target)
    print(f"Train samples: {len(train_df)} | Val samples: {len(val_df)} | Test samples: {len(test_df)}")

    # 3. Feature Extraction (HOG + Texture Moments)
    print("\n[Step 3/5] Extracting HOG and texture features (CLAHE enhanced)...")
    X_train, y_train = extract_features_for_df(train_df, target_type=args.target, desc="Train Features")
    X_val, y_val = extract_features_for_df(val_df, target_type=args.target, desc="Val Features")
    X_test, y_test = extract_features_for_df(test_df, target_type=args.target, desc="Test Features")
    print(f"Feature vector dimensionality: {X_train.shape[1]}")

    # 4. Model Training
    print(f"\n[Step 4/5] Fitting {args.model} classifier...")
    start_time = time.time()
    classifier = BaselineClassifier(classifier_type=args.model, target_type=args.target)
    classifier.fit(X_train, y_train)
    train_duration = time.time() - start_time
    print(f"Training completed in {train_duration:.2f} seconds.")

    # 5. Evaluation on Unseen Test Split
    print("\n[Step 5/5] Evaluating performance on held-out test split...")
    results = classifier.evaluate(X_test, y_test)
    print("\n" + "-" * 50)
    print(f"TEST ACCURACY:          {results['accuracy'] * 100:.2f}%")
    print(f"BALANCED ACCURACY:      {results['balanced_accuracy'] * 100:.2f}%")
    print(f"MACRO F1 SCORE:         {results['macro_f1']:.4f}")
    print("-" * 50)

    # Confusion matrix
    cm_path = plot_confusion_matrix(
        results["y_test"],
        results["y_pred"],
        class_names=classifier.classes,
        title=f"Confusion Matrix: {args.model.upper()} ({args.target.upper()})",
        save_filename=f"confusion_matrix_{args.model}_{args.target}.png",
    )
    print(f"Saved confusion matrix plot to: {cm_path}")

    # Save model
    save_path = classifier.save()
    print(f"\nModel checkpoint and metadata saved to: {save_path}")
    print("\nBaseline pipeline execution completed successfully.")


if __name__ == "__main__":
    main()
