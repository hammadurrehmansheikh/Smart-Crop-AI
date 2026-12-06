"""Model evaluation script generating test metrics, confusion matrix, and classification report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from ai.preprocessing import (
    DatasetNotFoundError,
    build_tf_dataset,
    discover_dataset_samples,
    load_preprocessing_artifacts,
    split_dataset,
)
from config import (
    DEFAULT_MODEL_PATH,
    IMAGE_SIZE,
    PREPROCESS_ARTIFACTS_PATH,
    RAW_DATA_DIR,
    REPORTS_DIR,
    SUPPORTED_CROPS,
    TRAINING_METADATA_PATH,
)


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], output_path: Path) -> Path:
    """Render and save a labeled confusion matrix PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig_size = max(8, min(20, len(class_names) * 0.7))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Greens)
    ax.figure.colorbar(im, ax=ax)

    short_names = [name.replace("___", "\n") for name in class_names]
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=short_names,
        yticklabels=short_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title="Smart Crop AI - Test Set Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def evaluate_model(
    data_dir: Path = RAW_DATA_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
    artifacts_path: Path = PREPROCESS_ARTIFACTS_PATH,
    batch_size: int = 32,
    filter_supported_crops: bool = True,
    reports_dir: Path = REPORTS_DIR,
    metadata_path: Optional[Path] = TRAINING_METADATA_PATH,
) -> Dict[str, Any]:
    """Evaluate a saved Keras model on the 10% held-out test split."""
    import tensorflow as tf

    if not Path(model_path).is_file():
        raise FileNotFoundError(f"Trained Keras model not found at: {model_path}")

    artifacts = load_preprocessing_artifacts(artifacts_path)
    class_names = list(artifacts["class_names"])
    class_to_idx = dict(artifacts["class_to_idx"])
    norm_mode = str(artifacts.get("normalization_mode", "mobilenetv2"))
    image_size = tuple(artifacts.get("image_size", IMAGE_SIZE))

    allowed_crops = list(SUPPORTED_CROPS.keys()) if filter_supported_crops else None
    image_paths, raw_labels, discovered_classes = discover_dataset_samples(
        data_dir=Path(data_dir),
        allowed_crops=allowed_crops,
        min_samples_per_class=2,
    )

    # Align discovered labels to the model's saved class_to_idx
    aligned_paths: list[str] = []
    aligned_labels: list[int] = []
    for path, raw_idx in zip(image_paths, raw_labels):
        cname = discovered_classes[raw_idx]
        if cname in class_to_idx:
            aligned_paths.append(path)
            aligned_labels.append(class_to_idx[cname])

    if not aligned_paths:
        raise DatasetNotFoundError("No dataset images matched the trained model's class labels.")

    splits = split_dataset(aligned_paths, aligned_labels)
    test_x, test_y = splits["test"]
    test_ds = build_tf_dataset(
        test_x,
        test_y,
        image_size=image_size,
        batch_size=batch_size,
        normalization_mode=norm_mode,
        augment=False,
        shuffle=False,
    )

    model = tf.keras.models.load_model(model_path)
    probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    y_true = np.array(test_y)

    acc = float(accuracy_score(y_true, y_pred))
    label_indices = list(range(len(class_names)))
    report_txt = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=class_names,
        zero_division=0,
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=label_indices)

    reports_dir.mkdir(parents=True, exist_ok=True)
    cm_path = plot_confusion_matrix(cm, class_names, reports_dir / "confusion_matrix.png")
    report_txt_path = reports_dir / "classification_report.txt"
    report_json_path = reports_dir / "classification_report.json"
    report_txt_path.write_text(report_txt, encoding="utf-8")
    report_json_path.write_text(json.dumps(report_dict, indent=2), encoding="utf-8")

    # Update training metadata with verified evaluation metrics if metadata exists
    if metadata_path is not None and metadata_path.is_file():
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        meta["test_accuracy"] = round(acc * 100.0, 2)
        meta["confusion_matrix_path"] = str(cm_path)
        meta["classification_report_path"] = str(report_txt_path)
        metadata_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "test_samples": len(test_y),
        "test_accuracy": round(acc * 100.0, 2),
        "confusion_matrix_path": str(cm_path),
        "classification_report_txt": str(report_txt_path),
        "classification_report": report_dict,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained Smart Crop AI model.")
    parser.add_argument("--data-dir", type=Path, default=RAW_DATA_DIR, help="Dataset root directory.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH, help="Path to .keras model.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for evaluation.")
    parser.add_argument("--all-crops", action="store_true", help="Evaluate all crops in dataset.")
    args = parser.parse_args()

    result = evaluate_model(
        data_dir=args.data_dir,
        model_path=args.model_path,
        batch_size=args.batch_size,
        filter_supported_crops=not args.all_crops,
    )
    print(f"Test Samples: {result['test_samples']}")
    print(f"Measured Test Accuracy: {result['test_accuracy']}%")
    print(f"Confusion Matrix saved to: {result['confusion_matrix_path']}")
    print(f"Classification Report saved to: {result['classification_report_txt']}")


if __name__ == "__main__":
    main()
