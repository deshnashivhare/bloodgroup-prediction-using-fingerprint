"""
Training and Evaluation Script for Deep Learning Convolutional Neural Network (CNN).
Trains FingerprintCNN with PyTorch, on-the-fly augmentation, and early stopping.
"""

import argparse
import sys
import time
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from torch.utils.data import DataLoader

from src.config import (
    BATCH_SIZE,
    NUM_EPOCHS,
    LEARNING_RATE,
    EARLY_STOPPING_PATIENCE,
    OUTPUTS_DIR,
    MODELS_DIR,
)
from src.dataset_loader import (
    scan_dataset_directory,
    split_dataset,
    FingerprintDataset,
)
from src.cnn_model import CNNTrainer
from src.metrics_utils import (
    plot_confusion_matrix,
    plot_training_history,
)


def main():
    parser = argparse.ArgumentParser(description="Train FingerprintCNN for blood group prediction.")
    parser.add_argument("--target", type=str, default="abo", choices=["abo", "8class"],
                        help="Target classification mode: 'abo' (4 classes) or '8class' (8 classes, ABO+Rh)")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs (default: 15)")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help=f"Batch size (default: {BATCH_SIZE})")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help=f"Learning rate (default: {LEARNING_RATE})")
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE, help="Early stopping patience")
    parser.add_argument("--sample_size", type=int, default=None, help="Optional subsample size")
    args = parser.parse_args()

    print("=" * 70)
    print("BLOOD GROUP PREDICTION USING FINGERPRINTS - DEEP LEARNING CNN PIPELINE")
    print(f"Architecture: FingerprintCNN | Target: {args.target.upper()}")
    print("=" * 70)

    # 1. Dataset Scan & Split
    print("\n[Step 1/5] Ingesting dataset and preparing splits...")
    df = scan_dataset_directory()
    print(f"Total dataset samples: {len(df)}")

    if args.sample_size and args.sample_size < len(df):
        print(f"Subsampling to {args.sample_size} records...")
        df = df.sample(n=args.sample_size, random_state=42).reset_index(drop=True)

    train_df, val_df, test_df = split_dataset(df, target_type=args.target)
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    # 2. PyTorch Datasets & DataLoaders
    print("\n[Step 2/5] Initializing PyTorch DataLoaders with CLAHE and Augmentations...")
    train_dataset = FingerprintDataset(train_df, target_type=args.target, augment=True)
    val_dataset = FingerprintDataset(val_df, target_type=args.target, augment=False)
    test_dataset = FingerprintDataset(test_df, target_type=args.target, augment=False)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # 3. Model Setup & Training
    print("\n[Step 3/5] Setting up FingerprintCNN trainer...")
    trainer = CNNTrainer(target_type=args.target)
    start_train_time = time.time()
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
    )
    train_duration = time.time() - start_train_time
    print(f"Training loop completed in {train_duration:.2f} seconds.")

    # 4. Plot Training History
    print("\n[Step 4/5] Generating training curves...")
    curves_path = plot_training_history(
        history,
        title_prefix=f"FingerprintCNN ({args.target.upper()})",
        save_filename=f"cnn_curves_{args.target}.png",
    )
    print(f"Saved learning curves to: {curves_path}")

    # 5. Evaluation on Unseen Test Set
    print("\n[Step 5/5] Evaluating model on unseen test dataset...")
    test_results = trainer.evaluate(test_loader)
    print("\n" + "=" * 50)
    print(f"CNN TEST ACCURACY:      {test_results['accuracy'] * 100:.2f}%")
    print(f"BALANCED ACCURACY:      {test_results['balanced_accuracy'] * 100:.2f}%")
    print(f"MACRO F1 SCORE:         {test_results['macro_f1']:.4f}")
    print(f"AVG INFERENCE LATENCY:  {test_results['latency_ms']:.2f} ms/sample")
    print("=" * 50)

    # Confusion matrix
    cm_path = plot_confusion_matrix(
        test_results["y_true"],
        test_results["y_pred"],
        class_names=trainer.classes,
        title=f"Confusion Matrix: FingerprintCNN ({args.target.upper()})",
        save_filename=f"confusion_matrix_cnn_{args.target}.png",
    )
    print(f"Saved confusion matrix plot to: {cm_path}")

    # Save Checkpoint
    checkpoint_path = trainer.save()
    print(f"Model saved to: {checkpoint_path}")
    print("\nDeep learning pipeline finished successfully.")


if __name__ == "__main__":
    main()
