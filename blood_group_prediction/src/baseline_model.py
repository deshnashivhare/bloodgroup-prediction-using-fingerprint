"""
Baseline Machine Learning Classifier using HOG + Texture Features and Random Forest / SVM.
Includes majority-class reference baseline and model persistence.
"""

from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, f1_score, balanced_accuracy_score

from src.config import (
    MODELS_DIR,
    RANDOM_SEED,
    CLASSES_ABO,
    CLASSES_8,
    IDX_TO_CLASS_ABO,
    IDX_TO_CLASS_8,
)
from src.preprocessing import preprocess_pipeline, extract_multiscale_features


class BaselineClassifier:
    """
    Random Forest & SVM Baseline Classifier for Blood Group Prediction.
    """
    def __init__(
        self,
        classifier_type: str = "random_forest",
        target_type: str = "abo",
        random_state: int = RANDOM_SEED,
    ):
        self.classifier_type = classifier_type.lower()
        self.target_type = target_type.lower()
        self.random_state = random_state
        self.classes = CLASSES_ABO if self.target_type == "abo" else CLASSES_8
        self.idx_to_class = IDX_TO_CLASS_ABO if self.target_type == "abo" else IDX_TO_CLASS_8

        if self.classifier_type == "random_forest":
            self.model = RandomForestClassifier(
                n_estimators=150,
                max_depth=16,
                min_samples_split=4,
                n_jobs=-1,
                random_state=self.random_state,
                class_weight="balanced",
            )
        elif self.classifier_type == "svm":
            self.model = SVC(
                kernel="rbf",
                C=1.0,
                probability=True,
                class_weight="balanced",
                random_state=self.random_state,
            )
        elif self.classifier_type == "dummy":
            self.model = DummyClassifier(strategy="most_frequent")
        else:
            raise ValueError(f"Unknown classifier type: {classifier_type}")

        self.is_trained = False
        self.metadata: Dict[str, Any] = {}

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "BaselineClassifier":
        """
        Train the baseline classifier on extracted feature vectors.
        """
        self.model.fit(X_train, y_train)
        self.is_trained = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class indices for feature matrix X.
        """
        if not self.is_trained:
            raise RuntimeError("Model is not trained. Call fit() first.")
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probability distribution for feature matrix X.
        """
        if not self.is_trained:
            raise RuntimeError("Model is not trained. Call fit() first.")
        return self.model.predict_proba(X)

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """
        Evaluate classification metrics on unseen test features.
        """
        y_pred = self.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        report = classification_report(
            y_test,
            y_pred,
            target_names=[self.idx_to_class[i] for i in sorted(np.unique(y_test))],
            output_dict=True,
            zero_division=0,
        )

        results = {
            "accuracy": float(acc),
            "balanced_accuracy": float(bal_acc),
            "macro_f1": float(macro_f1),
            "classification_report": report,
            "y_test": y_test,
            "y_pred": y_pred,
        }
        self.metadata.update(results)
        return results

    def predict_single_image(self, image_input) -> Dict[str, Any]:
        """
        End-to-end inference on a single image.
        Preprocesses, extracts HOG+texture features, and returns prediction with probabilities.
        """
        prep = preprocess_pipeline(image_input, enhance_clahe=True, normalize=False)
        feats = extract_multiscale_features(prep).reshape(1, -1)
        pred_idx = int(self.predict(feats)[0])
        probabilities = self.predict_proba(feats)[0]

        prob_dict = {
            self.idx_to_class[i]: float(prob)
            for i, prob in enumerate(probabilities)
        }

        return {
            "predicted_class": self.idx_to_class[pred_idx],
            "predicted_idx": pred_idx,
            "confidence": float(probabilities[pred_idx]),
            "probabilities": prob_dict,
        }

    def save(self, filepath: Optional[Path] = None) -> Path:
        """
        Persist model and metadata to disk.
        """
        if filepath is None:
            filename = f"baseline_{self.classifier_type}_{self.target_type}.joblib"
            filepath = MODELS_DIR / filename
        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model": self.model,
            "classifier_type": self.classifier_type,
            "target_type": self.target_type,
            "classes": self.classes,
            "idx_to_class": self.idx_to_class,
            "metadata": self.metadata,
        }, filepath)
        print(f"Model saved successfully to {filepath}")
        return filepath

    @classmethod
    def load(cls, filepath: Path) -> "BaselineClassifier":
        """
        Load a saved baseline model from disk.
        """
        data = joblib.load(filepath)
        instance = cls(
            classifier_type=data["classifier_type"],
            target_type=data["target_type"],
        )
        instance.model = data["model"]
        instance.classes = data["classes"]
        instance.idx_to_class = data["idx_to_class"]
        instance.metadata = data.get("metadata", {})
        instance.is_trained = True
        return instance
