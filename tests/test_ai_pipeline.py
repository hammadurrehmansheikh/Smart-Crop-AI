"""End-to-end test of training, saving (.keras + .joblib), evaluation, and prediction."""

from __future__ import annotations

import io
from pathlib import Path
from PIL import Image

from ai.evaluate import evaluate_model
from ai.predict import CropDiseasePredictor
from ai.train import build_custom_cnn_model
from ai.preprocessing import build_tf_dataset, save_preprocessing_artifacts


def _make_colored_leaf(path: Path, rgb: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (64, 64), color=rgb)
    img.save(path, format="JPEG")


def test_cnn_save_load_evaluate_and_predict(tmp_path):
    # Create tiny synthetic test fixture ONLY inside pytest tmp_path to verify Keras I/O mechanics
    data_root = tmp_path / "dataset"
    classes = {
        "Tomato___healthy": (30, 170, 50),
        "Tomato___Early_blight": (150, 90, 40),
    }
    paths = []
    labels = []
    class_names = sorted(classes.keys())
    for idx, cname in enumerate(class_names):
        for i in range(10):
            img_file = data_root / cname / f"sample_{i}.jpg"
            _make_colored_leaf(img_file, classes[cname])
            paths.append(str(img_file))
            labels.append(idx)

    model_path = tmp_path / "test_model.keras"
    prep_path = tmp_path / "prep.joblib"
    save_preprocessing_artifacts(
        class_names=class_names,
        image_size=(64, 64),
        normalization_mode="rescale",
        artifacts_path=prep_path,
    )

    ds = build_tf_dataset(paths, labels, image_size=(64, 64), batch_size=5, normalization_mode="rescale")
    model = build_custom_cnn_model(num_classes=len(class_names), image_size=(64, 64))
    model.fit(ds, epochs=1, verbose=0)
    model.save(model_path)

    eval_result = evaluate_model(
        data_dir=data_root,
        model_path=model_path,
        artifacts_path=prep_path,
        batch_size=5,
        filter_supported_crops=True,
        reports_dir=tmp_path / "reports",
        metadata_path=None,
    )
    assert eval_result["test_samples"] > 0
    assert 0.0 <= eval_result["test_accuracy"] <= 100.0

    predictor = CropDiseasePredictor(model_path=model_path, artifacts_path=prep_path)
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(30, 170, 50)).save(buf, format="JPEG")
    res = predictor.predict_bytes(buf.getvalue(), filename="test_leaf.jpg", top_k=2)

    assert res.crop_name == "Tomato"
    assert len(res.top_predictions) == 2
    assert 0.0 <= res.confidence <= 100.0
