"""Image preprocessing, validation, augmentation, and dataset splitting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import joblib
import numpy as np
from sklearn.model_selection import train_test_split

from config import (
    ALLOWED_IMAGE_EXTENSIONS,
    IMAGE_SIZE,
    PREPROCESS_ARTIFACTS_PATH,
    RANDOM_SEED,
    TEST_SPLIT_RATIO,
    TRAIN_SPLIT_RATIO,
    VAL_SPLIT_RATIO,
)
from utils.helpers import parse_class_label
from utils.validators import ValidationError, validate_image_bytes


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the training or evaluation dataset directory is missing or empty."""


def normalize_image_array(image_rgb: np.ndarray, mode: str = "mobilenetv2") -> np.ndarray:
    """Normalize an RGB uint8/float image array according to model architecture."""
    arr = image_rgb.astype(np.float32)
    if mode == "mobilenetv2":
        return (arr / 127.5) - 1.0
    if mode == "rescale":
        return arr / 255.0
    raise ValueError(f"Unsupported normalization mode: {mode}")


def preprocess_image_bytes(
    file_bytes: bytes,
    filename: str = "upload.jpg",
    image_size: Tuple[int, int] = IMAGE_SIZE,
    normalization_mode: str = "mobilenetv2",
) -> np.ndarray:
    """Validate, decode, resize, and normalize image bytes into shape (H, W, 3)."""
    validate_image_bytes(file_bytes, filename)

    np_buffer = np.frombuffer(file_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ValidationError("OpenCV failed to decode the uploaded image.")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    target_w, target_h = image_size
    interp = cv2.INTER_AREA if (w > target_w or h > target_h) else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (target_w, target_h), interpolation=interp)

    return normalize_image_array(resized, mode=normalization_mode)


def preprocess_image_path(
    image_path: Path,
    image_size: Tuple[int, int] = IMAGE_SIZE,
    normalization_mode: str = "mobilenetv2",
) -> np.ndarray:
    """Load an image file from disk and preprocess it for inference."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    return preprocess_image_bytes(
        path.read_bytes(),
        filename=path.name,
        image_size=image_size,
        normalization_mode=normalization_mode,
    )


def _resolve_class_root(data_dir: Path) -> Path:
    """Handle common PlantVillage nested directories such as 'color/' or 'PlantVillage/'."""
    if not data_dir.exists() or not data_dir.is_dir():
        raise DatasetNotFoundError(
            f"Dataset directory does not exist: {data_dir}. "
            "Please download the PlantVillage dataset (and optional Wheat/Cotton datasets) "
            "and place class folders under this directory."
        )

    subdirs = [p for p in data_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]
    if len(subdirs) == 1 and subdirs[0].name.lower() in {"color", "plantvillage", "raw", "train"}:
        return subdirs[0]
    return data_dir


def discover_dataset_samples(
    data_dir: Path,
    allowed_crops: Optional[Sequence[str]] = None,
    min_samples_per_class: int = 1,
) -> Tuple[List[str], List[int], List[str]]:
    """Discover class directories and image file paths for training/evaluation.

    Returns:
        (image_paths, integer_labels, class_names)
    """
    root = _resolve_class_root(Path(data_dir))
    allowed_lower = {c.lower() for c in allowed_crops} if allowed_crops else None

    class_dirs = sorted(
        [p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")],
        key=lambda p: p.name,
    )

    selected_classes: List[Tuple[str, List[str]]] = []
    for cdir in class_dirs:
        if allowed_lower is not None:
            crop_name, _, _, _ = parse_class_label(cdir.name)
            if crop_name.lower() not in allowed_lower:
                continue

        images = sorted(
            str(p)
            for p in cdir.rglob("*")
            if p.is_file() and p.suffix.lower().lstrip(".") in ALLOWED_IMAGE_EXTENSIONS
        )
        if len(images) >= min_samples_per_class:
            selected_classes.append((cdir.name, images))

    if not selected_classes:
        raise DatasetNotFoundError(
            f"No valid class folders with images were found in '{root}'. "
            "Expected subfolders named like 'Tomato___Early_blight', 'Potato___Late_blight', "
            "'Wheat___Leaf_rust', 'Cotton___Bacterial_blight'."
        )

    class_names = [name for name, _ in selected_classes]
    image_paths: List[str] = []
    labels: List[int] = []
    for idx, (_, imgs) in enumerate(selected_classes):
        image_paths.extend(imgs)
        labels.extend([idx] * len(imgs))

    return image_paths, labels, class_names


def split_dataset(
    image_paths: Sequence[str],
    labels: Sequence[int],
    train_ratio: float = TRAIN_SPLIT_RATIO,
    val_ratio: float = VAL_SPLIT_RATIO,
    test_ratio: float = TEST_SPLIT_RATIO,
    random_state: int = RANDOM_SEED,
) -> Dict[str, Tuple[List[str], List[int]]]:
    """Perform an 80/10/10 train/validation/test split (stratified when possible)."""
    total = round(train_ratio + val_ratio + test_ratio, 6)
    if abs(total - 1.0) > 1e-4:
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")

    paths_list = list(image_paths)
    labels_list = list(labels)
    if len(paths_list) < 3:
        raise ValueError("Dataset must contain at least 3 samples to split.")

    # Check if stratified split is feasible across all classes
    unique_labels, counts = np.unique(labels_list, return_counts=True)
    n_classes = len(unique_labels)
    can_stratify_first = bool(np.all(counts >= 2)) and (len(paths_list) * (1.0 - train_ratio) >= n_classes)

    strat1 = labels_list if can_stratify_first else None
    x_train, x_temp, y_train, y_temp = train_test_split(
        paths_list,
        labels_list,
        test_size=(val_ratio + test_ratio),
        random_state=random_state,
        stratify=strat1,
    )

    rel_test = test_ratio / (val_ratio + test_ratio)
    _, temp_counts = np.unique(y_temp, return_counts=True)
    can_stratify_second = bool(np.all(temp_counts >= 2)) and (len(y_temp) * rel_test >= len(np.unique(y_temp)))

    strat2 = y_temp if can_stratify_second else None
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=rel_test,
        random_state=random_state,
        stratify=strat2,
    )

    return {
        "train": (list(x_train), list(y_train)),
        "val": (list(x_val), list(y_val)),
        "test": (list(x_test), list(y_test)),
    }


def save_preprocessing_artifacts(
    class_names: Sequence[str],
    image_size: Tuple[int, int] = IMAGE_SIZE,
    normalization_mode: str = "mobilenetv2",
    artifacts_path: Path = PREPROCESS_ARTIFACTS_PATH,
) -> Path:
    """Save compatible preprocessing metadata and label mapping with Joblib."""
    artifacts_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "class_names": list(class_names),
        "class_to_idx": {name: idx for idx, name in enumerate(class_names)},
        "idx_to_class": {idx: name for idx, name in enumerate(class_names)},
        "image_size": tuple(image_size),
        "normalization_mode": normalization_mode,
    }
    joblib.dump(payload, artifacts_path)
    return artifacts_path


def load_preprocessing_artifacts(
    artifacts_path: Path = PREPROCESS_ARTIFACTS_PATH,
) -> Dict[str, Any]:
    """Load preprocessing metadata and class label mappings via Joblib."""
    path = Path(artifacts_path)
    if not path.is_file():
        raise FileNotFoundError(f"Preprocessing artifacts file not found: {path}")
    data = joblib.load(path)
    if not isinstance(data, dict) or "class_names" not in data:
        raise ValueError("Invalid preprocessing artifacts format.")
    return data


def build_tf_dataset(
    image_paths: Sequence[str],
    labels: Sequence[int],
    image_size: Tuple[int, int] = IMAGE_SIZE,
    batch_size: int = 32,
    normalization_mode: str = "mobilenetv2",
    augment: bool = False,
    shuffle: bool = False,
    seed: int = RANDOM_SEED,
):
    """Create a TensorFlow tf.data.Dataset pipeline with resizing, normalization, and augmentation."""
    import tensorflow as tf

    target_h, target_w = image_size[1], image_size[0]

    augmentation_layer = None
    if augment:
        augmentation_layer = tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip("horizontal_and_vertical", seed=seed),
                tf.keras.layers.RandomRotation(0.15, seed=seed),
                tf.keras.layers.RandomZoom(0.15, seed=seed),
                tf.keras.layers.RandomContrast(0.1, seed=seed),
            ],
            name="leaf_data_augmentation",
        )

    def _load_image(path_tensor, label_tensor):
        raw = tf.io.read_file(path_tensor)
        img = tf.io.decode_image(raw, channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        img = tf.image.resize(img, [target_h, target_w], method="bilinear")
        img = tf.cast(img, tf.float32)
        return img, label_tensor

    ds = tf.data.Dataset.from_tensor_slices((list(image_paths), list(labels)))
    if shuffle:
        ds = ds.shuffle(buffer_size=max(len(image_paths), 1), seed=seed, reshuffle_each_iteration=True)

    ds = ds.map(_load_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)

    if augmentation_layer is not None:
        ds = ds.map(
            lambda x, y: (augmentation_layer(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    if normalization_mode == "mobilenetv2":
        ds = ds.map(lambda x, y: ((x / 127.5) - 1.0, y), num_parallel_calls=tf.data.AUTOTUNE)
    elif normalization_mode == "rescale":
        ds = ds.map(lambda x, y: (x / 255.0, y), num_parallel_calls=tf.data.AUTOTUNE)
    else:
        raise ValueError(f"Unsupported normalization_mode: {normalization_mode}")

    return ds.prefetch(tf.data.AUTOTUNE)
