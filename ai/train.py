"""Model training script for Smart Crop AI (MobileNetV2 transfer learning & Custom CNN)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ai.preprocessing import (
    DatasetNotFoundError,
    build_tf_dataset,
    discover_dataset_samples,
    save_preprocessing_artifacts,
    split_dataset,
)
from config import (
    CUSTOM_CNN_MODEL_PATH,
    DEFAULT_MODEL_PATH,
    IMAGE_SIZE,
    PREPROCESS_ARTIFACTS_PATH,
    RANDOM_SEED,
    RAW_DATA_DIR,
    REPORTS_DIR,
    SUPPORTED_CROPS,
    TRAINING_METADATA_PATH,
)


def build_mobilenetv2_model(
    num_classes: int,
    image_size: tuple[int, int] = IMAGE_SIZE,
    weights: Optional[str] = "imagenet",
    learning_rate: float = 1e-3,
):
    """Build a MobileNetV2 transfer-learning classifier in Keras."""
    import tensorflow as tf

    input_shape = (image_size[1], image_size[0], 3)
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=weights,
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=input_shape, name="leaf_image_input")
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(0.3, name="head_dropout_1")(x)
    x = tf.keras.layers.Dense(256, activation="relu", name="head_dense")(x)
    x = tf.keras.layers.Dropout(0.25, name="head_dropout_2")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="smart_crop_mobilenetv2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_custom_cnn_model(
    num_classes: int,
    image_size: tuple[int, int] = IMAGE_SIZE,
    learning_rate: float = 1e-3,
):
    """Build a lightweight multi-block CNN classifier from scratch."""
    import tensorflow as tf

    input_shape = (image_size[1], image_size[0], 3)
    inputs = tf.keras.Input(shape=input_shape, name="leaf_image_input")

    x = inputs
    for idx, filters in enumerate((32, 64, 128, 128), start=1):
        x = tf.keras.layers.Conv2D(filters, (3, 3), padding="same", use_bias=False, name=f"conv_{idx}")(x)
        x = tf.keras.layers.BatchNormalization(name=f"bn_{idx}")(x)
        x = tf.keras.layers.ReLU(name=f"relu_{idx}")(x)
        x = tf.keras.layers.MaxPooling2D((2, 2), name=f"pool_{idx}")(x)

    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(0.35, name="dropout_1")(x)
    x = tf.keras.layers.Dense(256, activation="relu", name="dense_1")(x)
    x = tf.keras.layers.Dropout(0.25, name="dropout_2")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="smart_crop_custom_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_training_history(history_dict: Dict[str, List[float]], output_path: Path) -> Path:
    """Save accuracy and loss curves from training history."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history_dict.get("loss", [])) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(epochs, history_dict.get("accuracy", []), label="Train Accuracy", color="#15803D", linewidth=2)
    if "val_accuracy" in history_dict:
        axes[0].plot(epochs, history_dict["val_accuracy"], label="Validation Accuracy", color="#0F766E", linewidth=2)
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history_dict.get("loss", []), label="Train Loss", color="#B91C1C", linewidth=2)
    if "val_loss" in history_dict:
        axes[1].plot(epochs, history_dict["val_loss"], label="Validation Loss", color="#D97706", linewidth=2)
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def train_model(
    data_dir: Path = RAW_DATA_DIR,
    arch: str = "mobilenetv2",
    epochs: int = 15,
    fine_tune_epochs: int = 5,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    filter_supported_crops: bool = True,
    weights: Optional[str] = "imagenet",
    model_output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run full dataset preparation, training, model saving, and test evaluation."""
    import tensorflow as tf

    tf.keras.utils.set_random_seed(RANDOM_SEED)

    allowed_crops = list(SUPPORTED_CROPS.keys()) if filter_supported_crops else None
    image_paths, labels, class_names = discover_dataset_samples(
        data_dir=Path(data_dir),
        allowed_crops=allowed_crops,
        min_samples_per_class=2,
    )

    splits = split_dataset(image_paths, labels)
    train_x, train_y = splits["train"]
    val_x, val_y = splits["val"]
    test_x, test_y = splits["test"]

    norm_mode = "mobilenetv2" if arch == "mobilenetv2" else "rescale"
    train_ds = build_tf_dataset(
        train_x, train_y, IMAGE_SIZE, batch_size=batch_size, normalization_mode=norm_mode, augment=True, shuffle=True
    )
    val_ds = build_tf_dataset(
        val_x, val_y, IMAGE_SIZE, batch_size=batch_size, normalization_mode=norm_mode, augment=False, shuffle=False
    )
    test_ds = build_tf_dataset(
        test_x, test_y, IMAGE_SIZE, batch_size=batch_size, normalization_mode=norm_mode, augment=False, shuffle=False
    )

    save_preprocessing_artifacts(
        class_names=class_names,
        image_size=IMAGE_SIZE,
        normalization_mode=norm_mode,
        artifacts_path=PREPROCESS_ARTIFACTS_PATH,
    )

    if arch == "mobilenetv2":
        model = build_mobilenetv2_model(len(class_names), IMAGE_SIZE, weights=weights, learning_rate=learning_rate)
        target_model_path = model_output_path or DEFAULT_MODEL_PATH
    elif arch == "cnn":
        model = build_custom_cnn_model(len(class_names), IMAGE_SIZE, learning_rate=learning_rate)
        target_model_path = model_output_path or CUSTOM_CNN_MODEL_PATH
    else:
        raise ValueError(f"Unsupported architecture '{arch}'. Choose 'mobilenetv2' or 'cnn'.")

    target_model_path.parent.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(target_model_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )
    merged_history: Dict[str, List[float]] = {
        k: [float(v) for v in vals] for k, vals in history.history.items()
    }

    # Optional fine-tuning phase for MobileNetV2
    if arch == "mobilenetv2" and fine_tune_epochs > 0:
        base_layer = model.get_layer("mobilenetv2_1.00_224")
        base_layer.trainable = True
        for layer in base_layer.layers[:-30]:
            layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate * 0.1),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        ft_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=fine_tune_epochs,
            callbacks=callbacks,
            verbose=1,
        )
        for k, vals in ft_history.history.items():
            merged_history.setdefault(k, []).extend([float(v) for v in vals])

    # Ensure final model is saved in Keras format
    model.save(target_model_path)

    # Evaluate on held-out test set
    test_loss, test_acc = model.evaluate(test_ds, verbose=0)

    history_plot_path = REPORTS_DIR / "training_history.png"
    plot_training_history(merged_history, history_plot_path)
    (REPORTS_DIR / "training_history.json").write_text(json.dumps(merged_history, indent=2), encoding="utf-8")

    metadata: Dict[str, Any] = {
        "architecture": arch,
        "model_path": str(target_model_path),
        "preprocessing_path": str(PREPROCESS_ARTIFACTS_PATH),
        "dataset_dir": str(Path(data_dir).resolve()),
        "num_classes": len(class_names),
        "class_names": class_names,
        "split_counts": {
            "train": len(train_x),
            "val": len(val_x),
            "test": len(test_x),
        },
        "test_loss": round(float(test_loss), 4),
        "test_accuracy": round(float(test_acc) * 100.0, 2),
        "history_plot": str(history_plot_path),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    TRAINING_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Smart Crop AI disease detection model.")
    parser.add_argument("--data-dir", type=Path, default=RAW_DATA_DIR, help="Path to dataset root folder.")
    parser.add_argument("--arch", choices=["mobilenetv2", "cnn"], default="mobilenetv2", help="Model architecture.")
    parser.add_argument("--epochs", type=int, default=15, help="Initial training epochs.")
    parser.add_argument("--fine-tune-epochs", type=int, default=5, help="MobileNetV2 fine-tuning epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate.")
    parser.add_argument(
        "--all-crops",
        action="store_true",
        help="Include all crops in dataset rather than filtering to SUPPORTED_CROPS.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Train MobileNetV2 without downloading ImageNet weights.",
    )
    args = parser.parse_args()

    try:
        meta = train_model(
            data_dir=args.data_dir,
            arch=args.arch,
            epochs=args.epochs,
            fine_tune_epochs=args.fine_tune_epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            filter_supported_crops=not args.all_crops,
            weights=None if args.no_pretrained else "imagenet",
        )
        print(json.dumps(meta, indent=2))
    except DatasetNotFoundError as exc:
        print(f"\n[Dataset Setup Required]\n{exc}\n")
        print(
            "Instructions:\n"
            "1. Download the PlantVillage dataset (and optional Wheat/Cotton leaf disease datasets).\n"
            "2. Extract class directories (e.g., Tomato___Early_blight, Potato___Late_blight) into:\n"
            f"   {RAW_DATA_DIR}\n"
            "3. Re-run: python -m ai.train --data-dir data/raw --arch mobilenetv2 --epochs 15\n"
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
