"""Real AI inference engine for Smart Crop AI.

Never fabricates predictions. If a trained Keras model is missing or incomplete,
clearly reports ModelNotReadyError so the UI prompts for model training.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ai.preprocessing import load_preprocessing_artifacts, preprocess_image_bytes
from config import (
    CUSTOM_CNN_MODEL_PATH,
    DEFAULT_MODEL_PATH,
    IMAGE_SIZE,
    PREPROCESS_ARTIFACTS_PATH,
    TRAINING_METADATA_PATH,
)
from utils.helpers import parse_class_label


class ModelNotReadyError(RuntimeError):
    """Raised when inference is requested without a trained model on disk."""


@dataclass
class PredictionItem:
    raw_label: str
    crop_name: str
    disease_name: str
    disease_key: str
    is_healthy: bool
    confidence: float


@dataclass
class PredictionResult:
    crop_name: str
    disease_name: str
    disease_key: str
    is_healthy: bool
    confidence: float
    top_predictions: List[PredictionItem]
    model_architecture: str


def resolve_active_model_path() -> Optional[Path]:
    """Return the first available trained Keras model path, or None if untrained."""
    for candidate in (DEFAULT_MODEL_PATH, CUSTOM_CNN_MODEL_PATH):
        if candidate.is_file():
            return candidate
    return None


def get_model_status() -> Dict[str, Any]:
    """Inspect trained model availability and honest training metadata."""
    model_path = resolve_active_model_path()
    artifacts_exists = PREPROCESS_ARTIFACTS_PATH.is_file()
    metadata: Dict[str, Any] = {}
    if TRAINING_METADATA_PATH.is_file():
        try:
            metadata = json.loads(TRAINING_METADATA_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metadata = {}

    is_ready = bool(model_path is not None and artifacts_exists)
    classes_count = 0
    if artifacts_exists:
        try:
            artifacts = load_preprocessing_artifacts(PREPROCESS_ARTIFACTS_PATH)
            classes_count = len(artifacts.get("class_names", []))
        except Exception:
            is_ready = False

    reason = None
    if model_path is None:
        reason = (
            "No trained Keras model (.keras) was found in the models/ directory. "
            "Train the model using PlantVillage dataset before running predictions."
        )
    elif not artifacts_exists:
        reason = (
            "Preprocessing artifacts (preprocessing_artifacts.joblib) are missing in models/. "
            "Re-run training to generate compatible class mappings."
        )

    return {
        "is_ready": is_ready,
        "model_path": str(model_path) if model_path else str(DEFAULT_MODEL_PATH),
        "artifacts_path": str(PREPROCESS_ARTIFACTS_PATH),
        "architecture": metadata.get("architecture", "MobileNetV2" if model_path == DEFAULT_MODEL_PATH else "CNN"),
        "classes_count": classes_count,
        "test_accuracy": metadata.get("test_accuracy"),
        "trained_at": metadata.get("trained_at"),
        "reason": reason,
    }


class CropDiseasePredictor:
    """Lazy-loading Keras inference wrapper."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        artifacts_path: Path = PREPROCESS_ARTIFACTS_PATH,
    ) -> None:
        self.model_path = Path(model_path) if model_path else resolve_active_model_path()
        self.artifacts_path = Path(artifacts_path)
        self._model = None
        self._artifacts: Optional[Dict[str, Any]] = None

    def load(self) -> None:
        """Load Keras model and joblib preprocessing artifacts from disk."""
        if self.model_path is None or not self.model_path.is_file():
            raise ModelNotReadyError(
                "Trained AI model not found. Please train the model with `python -m ai.train`."
            )
        if not self.artifacts_path.is_file():
            raise ModelNotReadyError(
                "Preprocessing artifacts not found. Please run `python -m ai.train` to generate them."
            )

        import tensorflow as tf

        self._artifacts = load_preprocessing_artifacts(self.artifacts_path)
        self._model = tf.keras.models.load_model(self.model_path)

    def predict_bytes(self, file_bytes: bytes, filename: str = "leaf.jpg", top_k: int = 3) -> PredictionResult:
        """Predict crop disease from validated uploaded image bytes."""
        if self._model is None or self._artifacts is None:
            self.load()
        assert self._model is not None and self._artifacts is not None

        image_size = tuple(self._artifacts.get("image_size", IMAGE_SIZE))
        norm_mode = str(self._artifacts.get("normalization_mode", "mobilenetv2"))
        class_names: List[str] = list(self._artifacts["class_names"])

        preprocessed = preprocess_image_bytes(
            file_bytes=file_bytes,
            filename=filename,
            image_size=image_size,
            normalization_mode=norm_mode,
        )
        batch = np.expand_dims(preprocessed, axis=0)
        probs = self._model.predict(batch, verbose=0)[0]

        k = min(top_k, len(class_names))
        top_indices = np.argsort(probs)[::-1][:k]

        top_items: List[PredictionItem] = []
        for idx in top_indices:
            raw_label = class_names[int(idx)]
            crop_name, disease_name, is_healthy, disease_key = parse_class_label(raw_label)
            top_items.append(
                PredictionItem(
                    raw_label=raw_label,
                    crop_name=crop_name,
                    disease_name=disease_name,
                    disease_key=disease_key,
                    is_healthy=is_healthy,
                    confidence=round(float(probs[int(idx)]) * 100.0, 2),
                )
            )

        primary = top_items[0]
        arch = "MobileNetV2" if "mobilenet" in str(self.model_path).lower() else "Custom CNN"
        return PredictionResult(
            crop_name=primary.crop_name,
            disease_name=primary.disease_name,
            disease_key=primary.disease_key,
            is_healthy=primary.is_healthy,
            confidence=primary.confidence,
            top_predictions=top_items,
            model_architecture=arch,
        )
