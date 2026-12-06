"""Central configuration for Smart Crop AI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

# Base directories
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
MODELS_DIR: Path = BASE_DIR / "models"
UPLOADS_DIR: Path = BASE_DIR / "uploads"
REPORTS_DIR: Path = BASE_DIR / "reports"
ASSETS_DIR: Path = BASE_DIR / "assets"

# Ensure runtime directories exist
for _dir in (DATA_DIR, MODELS_DIR, UPLOADS_DIR, REPORTS_DIR, ASSETS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Application metadata
APP_NAME: str = "Smart Crop AI"
APP_VERSION: str = "1.0.0"
TAGLINE_EN: str = "Intelligent Crop Health Monitoring & Disease Detection"
TAGLINE_UR: str = "ذہین فصل صحت کی نگرانی اور بیماریوں کی تشخیص"

# Database configuration (SQLite default, MySQL-ready via environment variables)
DEFAULT_SQLITE_PATH: Path = BASE_DIR / "smart_crop_ai.db"


def get_database_url() -> str:
    """Resolve database URL from environment or default to local SQLite.

    Supports upgrading to MySQL by setting SMART_CROP_DATABASE_URL or
    SMART_CROP_MYSQL_HOST / USER / PASSWORD / DATABASE environment variables.
    """
    explicit_url = os.getenv("SMART_CROP_DATABASE_URL", "").strip()
    if explicit_url:
        return explicit_url

    mysql_host = os.getenv("SMART_CROP_MYSQL_HOST", "").strip()
    if mysql_host:
        mysql_port = os.getenv("SMART_CROP_MYSQL_PORT", "3306").strip()
        mysql_user = os.getenv("SMART_CROP_MYSQL_USER", "").strip()
        mysql_password = os.getenv("SMART_CROP_MYSQL_PASSWORD", "")
        mysql_db = os.getenv("SMART_CROP_MYSQL_DATABASE", "smart_crop_ai").strip()
        if mysql_user and mysql_db:
            return (
                f"mysql+pymysql://{mysql_user}:{mysql_password}"
                f"@{mysql_host}:{mysql_port}/{mysql_db}?charset=utf8mb4"
            )

    return f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}"


# AI Model & Preprocessing artifact paths
DEFAULT_MODEL_PATH: Path = MODELS_DIR / "smart_crop_mobilenetv2.keras"
CUSTOM_CNN_MODEL_PATH: Path = MODELS_DIR / "smart_crop_cnn.keras"
PREPROCESS_ARTIFACTS_PATH: Path = MODELS_DIR / "preprocessing_artifacts.joblib"
TRAINING_METADATA_PATH: Path = MODELS_DIR / "training_metadata.json"

# Image processing & validation defaults
IMAGE_SIZE: Tuple[int, int] = (224, 224)
ALLOWED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png"}
MAX_UPLOAD_SIZE_BYTES: int = 10 * 1024 * 1024  # 10 MB

# Dataset split defaults (80% train / 10% validation / 10% test)
TRAIN_SPLIT_RATIO: float = 0.80
VAL_SPLIT_RATIO: float = 0.10
TEST_SPLIT_RATIO: float = 0.10
RANDOM_SEED: int = 42


@dataclass(frozen=True)
class CropDefinition:
    """Extensible crop metadata for supported crops."""

    key: str
    name_en: str
    name_ur: str
    scientific_name: str
    dataset_source: str
    description_en: str
    description_ur: str


# Registry designed for straightforward addition of new crops
SUPPORTED_CROPS: Dict[str, CropDefinition] = {
    "Tomato": CropDefinition(
        key="Tomato",
        name_en="Tomato",
        name_ur="ٹماٹر",
        scientific_name="Solanum lycopersicum",
        dataset_source="PlantVillage Dataset",
        description_en=(
            "High-value vegetable crop susceptible to fungal blights, "
            "bacterial spots, leaf mold, and viral infections."
        ),
        description_ur=(
            "ایک اہم سبزی کی فصل جو فنگل بلائٹ، بیکٹیریل داغ، "
            "پتوں کی پھپھوندی اور وائرل بیماریوں سے متاثر ہو سکتی ہے۔"
        ),
    ),
    "Potato": CropDefinition(
        key="Potato",
        name_en="Potato",
        name_ur="آلو",
        scientific_name="Solanum tuberosum",
        dataset_source="PlantVillage Dataset",
        description_en=(
            "Major staple tuber crop commonly affected by early blight and "
            "late blight under humid field conditions."
        ),
        description_ur=(
            "ایک بنیادی غذائی فصل جو مرطوب موسم میں عام طور پر "
            "ارلی بلائٹ اور لیٹ بلائٹ سے متاثر ہوتی ہے۔"
        ),
    ),
    "Wheat": CropDefinition(
        key="Wheat",
        name_en="Wheat",
        name_ur="گندم",
        scientific_name="Triticum aestivum",
        dataset_source="PlantVillage-compatible Wheat Leaf Disease Dataset",
        description_en=(
            "Primary cereal grain crop monitored closely for leaf rust, "
            "stripe rust, powdery mildew, and foliar blotch."
        ),
        description_ur=(
            "بنیادی اناج کی فصل جس کی پتوں کے زنگ (رسٹ)، پاؤڈری ملڈیو "
            "اور دھبوں کی بیماریوں کے لیے نگرانی کی جاتی ہے۔"
        ),
    ),
    "Cotton": CropDefinition(
        key="Cotton",
        name_en="Cotton",
        name_ur="کپاس",
        scientific_name="Gossypium hirsutum",
        dataset_source="PlantVillage-compatible Cotton Leaf & Pest Dataset",
        description_en=(
            "Key fiber cash crop vulnerable to bacterial blight, cotton leaf "
            "curl virus (CLCuV), Alternaria leaf spot, and sucking pests."
        ),
        description_ur=(
            "اہم نقد آور ریشہ دار فصل جو بیکٹیریل بلائٹ، پتہ مروڑ وائرس، "
            "الٹرنیریا دھبوں اور رس چوسنے والے کیڑوں سے متاثر ہوتی ہے۔"
        ),
    ),
}
