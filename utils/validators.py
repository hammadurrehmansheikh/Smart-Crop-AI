"""Input validation, image verification, and privacy-masking utilities."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Tuple

from PIL import Image, ImageFile, UnidentifiedImageError

from config import ALLOWED_IMAGE_EXTENSIONS, MAX_UPLOAD_SIZE_BYTES

# Reject truncated images explicitly rather than silently decoding partial frames
ImageFile.LOAD_TRUNCATED_IMAGES = False

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_PHONE_RE = re.compile(r"^\+?[\d\s\-()]{7,20}$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")


class ValidationError(ValueError):
    """Raised when user or file input fails validation."""


def sanitize_text(value: str, max_length: int = 255) -> str:
    """Strip whitespace and control characters from text input."""
    cleaned = _CONTROL_CHARS_RE.sub("", (value or "").strip())
    return cleaned[:max_length]


def validate_farmer_input(name: str, contact: str, region: str) -> Tuple[str, str, str]:
    """Validate and normalize farmer profile fields.

    Returns:
        Tuple of (cleaned_name, cleaned_contact, cleaned_region).

    Raises:
        ValidationError: If any field is invalid.
    """
    cleaned_name = sanitize_text(name, max_length=120)
    cleaned_contact = sanitize_text(contact, max_length=60)
    cleaned_region = sanitize_text(region, max_length=120)

    if len(cleaned_name) < 2:
        raise ValidationError("Farmer name must be at least 2 characters long.")

    if not cleaned_contact:
        raise ValidationError("Contact information (phone or email) is required.")

    is_email = bool(_EMAIL_RE.match(cleaned_contact))
    digits_only = re.sub(r"\D", "", cleaned_contact)
    is_phone = bool(_PHONE_RE.match(cleaned_contact)) and 7 <= len(digits_only) <= 15

    if not (is_email or is_phone):
        raise ValidationError(
            "Contact must be a valid phone number (7-15 digits) or email address."
        )

    if len(cleaned_region) < 2:
        raise ValidationError("Region / district must be at least 2 characters long.")

    return cleaned_name, cleaned_contact, cleaned_region


def mask_contact(contact: str | None) -> str:
    """Mask sensitive phone numbers or emails for privacy-conscious display."""
    if not contact:
        return "Anonymous"

    text = contact.strip()
    if "@" in text:
        local, domain = text.split("@", 1)
        if len(local) <= 2:
            masked_local = local[0] + "*"
        else:
            masked_local = local[:2] + "*" * min(len(local) - 2, 5)
        return f"{masked_local}@{domain}"

    digits = re.sub(r"\D", "", text)
    if len(digits) >= 6:
        return f"{text[:3]}***{digits[-3:]}"
    return "***"


def validate_image_bytes(file_bytes: bytes, filename: str) -> Tuple[int, int, str]:
    """Validate uploaded image extension, size, and binary integrity.

    Args:
        file_bytes: Raw bytes of the uploaded image.
        filename: Original filename.

    Returns:
        Tuple of (width, height, detected_format).

    Raises:
        ValidationError: If extension, size, or image payload is invalid.
    """
    if not filename or "." not in filename:
        raise ValidationError("Uploaded file must have a valid image extension (.jpg, .jpeg, .png).")

    ext = filename.rsplit(".", 1)[-1].lower().strip()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValidationError(
            f"Unsupported file format '.{ext}'. Only JPG, JPEG, and PNG images are allowed."
        )

    if not file_bytes:
        raise ValidationError("Uploaded file is empty.")

    if len(file_bytes) > MAX_UPLOAD_SIZE_BYTES:
        max_mb = MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)
        raise ValidationError(f"Uploaded file exceeds the {max_mb} MB size limit.")

    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.verify()

        with Image.open(io.BytesIO(file_bytes)) as img:
            img.load()
            width, height = img.size
            fmt = (img.format or ext).upper()
            if width < 16 or height < 16:
                raise ValidationError("Image dimensions are too small (minimum 16x16 pixels).")
            if fmt not in {"JPEG", "JPG", "PNG"}:
                raise ValidationError(f"Unsupported decoded image format: {fmt}.")
            return width, height, fmt
    except ValidationError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ValidationError(f"Corrupted or invalid image file: {exc}") from exc


def is_path_within_directory(target_path: Path, allowed_dir: Path) -> bool:
    """Return True if target_path resolves strictly inside allowed_dir."""
    try:
        resolved_target = target_path.resolve()
        resolved_base = allowed_dir.resolve()
        resolved_target.relative_to(resolved_base)
        return True
    except (OSError, ValueError):
        return False
