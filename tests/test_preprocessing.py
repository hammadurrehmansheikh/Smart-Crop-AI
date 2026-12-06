"""Tests for image preprocessing, dataset discovery/splitting, and model status."""

from __future__ import annotations

import io
import numpy as np
import pytest
from PIL import Image

from ai.predict import CropDiseasePredictor, ModelNotReadyError, get_model_status
from ai.preprocessing import (
    DatasetNotFoundError,
    discover_dataset_samples,
    load_preprocessing_artifacts,
    preprocess_image_bytes,
    save_preprocessing_artifacts,
    split_dataset,
)


def _jpeg_bytes(size=(120, 120), color=(40, 160, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="JPEG")
    return buf.getvalue()


def test_preprocess_image_bytes_shapes_and_ranges():
    raw = _jpeg_bytes()
    arr_mv2 = preprocess_image_bytes(raw, "test.jpg", image_size=(224, 224), normalization_mode="mobilenetv2")
    assert arr_mv2.shape == (224, 224, 3)
    assert arr_mv2.dtype == np.float32
    assert arr_mv2.min() >= -1.01 and arr_mv2.max() <= 1.01

    arr_res = preprocess_image_bytes(raw, "test.jpg", image_size=(224, 224), normalization_mode="rescale")
    assert arr_res.min() >= 0.0 and arr_res.max() <= 1.0


def test_dataset_discovery_and_80_10_10_split(tmp_path):
    raw_dir = tmp_path / "raw"
    classes = ["Tomato___healthy", "Tomato___Early_blight", "Potato___Late_blight"]
    for cname in classes:
        cdir = raw_dir / cname
        cdir.mkdir(parents=True)
        for i in range(10):
            (cdir / f"img_{i}.jpg").write_bytes(_jpeg_bytes())

    paths, labels, discovered = discover_dataset_samples(raw_dir, allowed_crops=["Tomato", "Potato"])
    assert len(paths) == 30
    assert discovered == sorted(classes)

    splits = split_dataset(paths, labels, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1)
    assert len(splits["train"][0]) == 24
    assert len(splits["val"][0]) == 3
    assert len(splits["test"][0]) == 3


def test_missing_dataset_raises_clear_error(tmp_path):
    with pytest.raises(DatasetNotFoundError):
        discover_dataset_samples(tmp_path / "does_not_exist")


def test_joblib_preprocessing_roundtrip(tmp_path):
    artifact_file = tmp_path / "prep.joblib"
    save_preprocessing_artifacts(
        class_names=["Tomato___healthy", "Tomato___Early_blight"],
        image_size=(224, 224),
        normalization_mode="mobilenetv2",
        artifacts_path=artifact_file,
    )
    loaded = load_preprocessing_artifacts(artifact_file)
    assert loaded["class_names"] == ["Tomato___healthy", "Tomato___Early_blight"]
    assert loaded["normalization_mode"] == "mobilenetv2"


def test_predictor_never_fabricates_when_model_missing(tmp_path):
    predictor = CropDiseasePredictor(
        model_path=tmp_path / "nonexistent.keras",
        artifacts_path=tmp_path / "nonexistent.joblib",
    )
    with pytest.raises(ModelNotReadyError):
        predictor.predict_bytes(_jpeg_bytes(), filename="leaf.jpg")

    status = get_model_status()
    assert "is_ready" in status
