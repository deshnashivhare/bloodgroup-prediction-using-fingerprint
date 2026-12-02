"""
Deep Learning Convolutional Neural Network (CNN) for Fingerprint-based Blood Group Prediction.
Implements FingerprintCNN with Conv2D, BatchNorm, LeakyReLU, MaxPool, Dropout,
alongside training loops, early stopping, and checkpointing.
"""

from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report

from src.config import (
    MODELS_DIR,
    IMAGE_SIZE,
    CLASSES_ABO,
    CLASSES_8,
    IDX_TO_CLASS_ABO,
    IDX_TO_CLASS_8,
    NUM_EPOCHS,
    LEARNING_RATE,
    EARLY_STOPPING_PATIENCE,
    WEIGHT_DECAY,
)
from src.preprocessing import preprocess_pipeline


class FingerprintCNN(nn.Module):
    """
    Multi-stage Deep Convolutional Neural Network designed for fingerprint ridge pattern classification.
    Features residual-like convolutional blocks with batch normalization and dropout regularization.
    """
    def __init__(self, num_classes: int = 4, in_channels: int = 1):
        super(FingerprintCNN, self).__init__()
        self.num_classes = num_classes

        # Conv Block 1: 128x128 -> 64x64
        self.conv1_1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1_1 = nn.BatchNorm2d(32)
        self.conv1_2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.bn1_2 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.drop1 = nn.Dropout2d(0.15)

        # Conv Block 2: 64x64 -> 32x32
        self.conv2_1 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2_1 = nn.BatchNorm2d(64)
        self.conv2_2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn2_2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.drop2 = nn.Dropout2d(0.20)

        # Conv Block 3: 32x32 -> 16x16
        self.conv3_1 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3_1 = nn.BatchNorm2d(128)
        self.conv3_2 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn3_2 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.drop3 = nn.Dropout2d(0.25)

        # Conv Block 4: 16x16 -> 8x8
        self.conv4_1 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4_1 = nn.BatchNorm2d(256)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.drop4 = nn.Dropout2d(0.30)

        # Classification Head
        self.fc1 = nn.Linear(256 * 4 * 4, 256)
        self.bn_fc = nn.BatchNorm1d(256)
        self.drop_fc = nn.Dropout(0.40)
        self.fc_out = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Block 1
        x = F.leaky_relu(self.bn1_1(self.conv1_1(x)), 0.1)
        x = F.leaky_relu(self.bn1_2(self.conv1_2(x)), 0.1)
        x = self.drop1(self.pool1(x))

        # Block 2
        x = F.leaky_relu(self.bn2_1(self.conv2_1(x)), 0.1)
        x = F.leaky_relu(self.bn2_2(self.conv2_2(x)), 0.1)
        x = self.drop2(self.pool2(x))

        # Block 3
        x = F.leaky_relu(self.bn3_1(self.conv3_1(x)), 0.1)
        x = F.leaky_relu(self.bn3_2(self.conv3_2(x)), 0.1)
        x = self.drop3(self.pool3(x))

        # Block 4
        x = F.leaky_relu(self.bn4_1(self.conv4_1(x)), 0.1)
        x = self.drop4(self.adaptive_pool(x))

        # Flatten & FC
        x = x.view(x.size(0), -1)
        x = F.leaky_relu(self.bn_fc(self.fc1(x)), 0.1)
        x = self.drop_fc(x)
        out = self.fc_out(x)
        return out


class CNNTrainer:
    """
    Wrapper for training, evaluating, and running inference with FingerprintCNN.
    """
    def __init__(
        self,
        target_type: str = "abo",
        device: Optional[str] = None,
    ):
        self.target_type = target_type.lower()
        self.num_classes = 4 if self.target_type == "abo" else 8
        self.classes = CLASSES_ABO if self.target_type == "abo" else CLASSES_8
        self.idx_to_class = IDX_TO_CLASS_ABO if self.target_type == "abo" else IDX_TO_CLASS_8

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = FingerprintCNN(num_classes=self.num_classes, in_channels=1).to(self.device)
        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
        }

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int = NUM_EPOCHS,
        lr: float = LEARNING_RATE,
        patience: int = EARLY_STOPPING_PATIENCE,
    ) -> Dict[str, List[float]]:
        """
        Train the CNN using CrossEntropyLoss and AdamW optimizer with Cosine Annealing.
        """
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None

        print(f"Training FingerprintCNN on {self.device} for {num_epochs} epochs...")

        for epoch in range(1, num_epochs + 1):
            # Training Phase
            self.model.train()
            total_train_loss = 0.0
            correct_train = 0
            total_train_samples = 0

            for images, labels in train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                total_train_loss += loss.item() * images.size(0)
                preds = outputs.argmax(dim=1)
                correct_train += (preds == labels).sum().item()
                total_train_samples += images.size(0)

            scheduler.step()

            avg_train_loss = total_train_loss / total_train_samples
            train_acc = correct_train / total_train_samples

            # Validation Phase
            self.model.eval()
            total_val_loss = 0.0
            correct_val = 0
            total_val_samples = 0

            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)

                    total_val_loss += loss.item() * images.size(0)
                    preds = outputs.argmax(dim=1)
                    correct_val += (preds == labels).sum().item()
                    total_val_samples += images.size(0)

            avg_val_loss = total_val_loss / total_val_samples
            val_acc = correct_val / total_val_samples

            self.history["train_loss"].append(avg_train_loss)
            self.history["val_loss"].append(avg_val_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_acc"].append(val_acc)

            print(
                f"Epoch [{epoch:02d}/{num_epochs:02d}] - "
                f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.4f}"
            )

            # Early stopping check
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_state = self.model.state_dict().copy()
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping triggered at epoch {epoch}.")
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return self.history

    def evaluate(self, test_loader: DataLoader) -> Dict[str, Any]:
        """
        Evaluate trained CNN on unseen test dataset.
        """
        self.model.eval()
        all_preds = []
        all_targets = []
        start_time = time.time()

        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                outputs = self.model(images)
                preds = outputs.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_targets.extend(labels.numpy())

        total_time = time.time() - start_time
        latency_ms = (total_time / len(all_targets)) * 1000

        y_true = np.array(all_targets)
        y_pred = np.array(all_preds)

        acc = accuracy_score(y_true, y_pred)
        bal_acc = balanced_accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        report = classification_report(
            y_true,
            y_pred,
            target_names=[self.idx_to_class[i] for i in sorted(np.unique(y_true))],
            output_dict=True,
            zero_division=0,
        )

        return {
            "accuracy": float(acc),
            "balanced_accuracy": float(bal_acc),
            "macro_f1": float(macro_f1),
            "latency_ms": float(latency_ms),
            "classification_report": report,
            "y_true": y_true,
            "y_pred": y_pred,
        }

    def predict_single_image(self, image_input) -> Dict[str, Any]:
        """
        Run end-to-end inference on a single image.
        """
        self.model.eval()
        preprocessed = preprocess_pipeline(
            image_input,
            target_size=IMAGE_SIZE,
            enhance_clahe=True,
            normalize=True,
        )
        tensor_img = torch.tensor(preprocessed, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor_img)
            probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
            pred_idx = int(probs.argmax())

        prob_dict = {
            self.idx_to_class[i]: float(prob)
            for i, prob in enumerate(probs)
        }

        return {
            "predicted_class": self.idx_to_class[pred_idx],
            "predicted_idx": pred_idx,
            "confidence": float(probs[pred_idx]),
            "probabilities": prob_dict,
        }

    def save(self, filepath: Optional[Path] = None) -> Path:
        """
        Save CNN checkpoint to disk.
        """
        if filepath is None:
            filepath = MODELS_DIR / f"cnn_{self.target_type}.pt"
        filepath.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "target_type": self.target_type,
            "num_classes": self.num_classes,
            "history": self.history,
            "classes": self.classes,
            "idx_to_class": self.idx_to_class,
        }, filepath)
        print(f"CNN model saved successfully to {filepath}")
        return filepath

    @classmethod
    def load(cls, filepath: Path, device: Optional[str] = None) -> "CNNTrainer":
        """
        Load CNN checkpoint from disk.
        """
        checkpoint = torch.load(filepath, map_location=device or "cpu")
        instance = cls(target_type=checkpoint["target_type"], device=device)
        instance.model.load_state_dict(checkpoint["model_state_dict"])
        instance.history = checkpoint.get("history", {})
        instance.classes = checkpoint["classes"]
        instance.idx_to_class = checkpoint["idx_to_class"]
        instance.model.eval()
        return instance
