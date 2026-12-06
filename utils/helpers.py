"""General helpers for file storage, label parsing, and formatting."""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple

from config import UPLOADS_DIR
from utils.validators import ValidationError, is_path_within_directory, validate_image_bytes


def generate_scan_uid() -> str:
    """Generate a unique human-readable scan identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    suffix = uuid.uuid4().hex[:6].upper()
    return f"SCN-{stamp}-{suffix}"


def save_uploaded_image(file_bytes: bytes, original_filename: str, uploads_dir: Path | None = None) -> Path:
    """Validate and safely store an uploaded leaf image under uploads_dir.

    Uses a UUID-based filename to prevent path traversal or collisions.
    """
    validate_image_bytes(file_bytes, original_filename)

    target_dir = uploads_dir or UPLOADS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    ext = original_filename.rsplit(".", 1)[-1].lower().strip()
    if ext == "jpeg":
        ext = "jpg"

    safe_name = f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:10]}.{ext}"
    dest_path = (target_dir / safe_name).resolve()

    if not is_path_within_directory(dest_path, target_dir):
        raise ValidationError("Invalid upload target path.")

    dest_path.write_bytes(file_bytes)
    return dest_path


def delete_uploaded_image(image_path_str: str, uploads_dir: Path | None = None) -> bool:
    """Safely delete an uploaded image if it resides inside the uploads directory."""
    if not image_path_str:
        return False
    target_dir = uploads_dir or UPLOADS_DIR
    candidate = Path(image_path_str)
    if not candidate.is_absolute():
        candidate = (target_dir.parent / candidate).resolve()

    if is_path_within_directory(candidate, target_dir) and candidate.is_file():
        candidate.unlink()
        return True
    return False


def parse_class_label(raw_label: str) -> Tuple[str, str, bool, str]:
    """Parse dataset class names such as 'Tomato___Early_blight' or 'Potato___healthy'.

    Returns:
        (crop_name, disease_name, is_healthy, normalized_key)
    """
    cleaned = (raw_label or "").strip()
    if not cleaned:
        return "Unknown", "Unknown", False, "Unknown"

    if "___" in cleaned:
        crop_part, disease_part = cleaned.split("___", 1)
    elif "__" in cleaned:
        crop_part, disease_part = cleaned.split("__", 1)
    elif "_" in cleaned:
        crop_part, disease_part = cleaned.split("_", 1)
    else:
        crop_part, disease_part = cleaned, "Unknown"

    # Normalize crop names like "Tomato", "Potato", "Wheat", "Cotton"
    crop_clean = re.sub(r"\(.*?\)", "", crop_part).replace("_", " ").strip().title()
    # Handle PlantVillage names such as "Corn_(maize)" or "Pepper,_bell"
    crop_clean = crop_clean.replace(",", "").strip()
    if crop_clean.lower().startswith("tomato"):
        crop_clean = "Tomato"
    elif crop_clean.lower().startswith("potato"):
        crop_clean = "Potato"
    elif crop_clean.lower().startswith("wheat"):
        crop_clean = "Wheat"
    elif crop_clean.lower().startswith("cotton"):
        crop_clean = "Cotton"

    disease_clean = disease_part.replace("_", " ").strip()
    is_healthy = "healthy" in disease_clean.lower()
    if is_healthy:
        disease_display = "Healthy"
    else:
        disease_display = re.sub(r"\s+", " ", disease_clean).title()

    normalized_key = f"{crop_clean}___{disease_part.strip().replace(' ', '_')}"
    return crop_clean, disease_display, is_healthy, normalized_key


def format_timestamp(dt: datetime | None) -> str:
    """Format UTC/naive timestamps cleanly for UI display."""
    if dt is None:
        return "-"
    return dt.strftime("%Y-%m-%d %H:%M")
