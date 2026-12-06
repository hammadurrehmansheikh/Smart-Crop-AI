"""Tests for validators, helpers, and bilingual translations."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from utils.helpers import parse_class_label, save_uploaded_image, delete_uploaded_image
from utils.translations import is_rtl, t
from utils.validators import ValidationError, mask_contact, validate_image_bytes


def _make_png_bytes(width: int = 64, height: int = 64, color=(34, 139, 34)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_validate_image_bytes_accepts_valid_png():
    raw = _make_png_bytes()
    w, h, fmt = validate_image_bytes(raw, "leaf.png")
    assert (w, h, fmt) == (64, 64, "PNG")


def test_validate_image_bytes_rejects_corrupted_and_invalid_ext():
    with pytest.raises(ValidationError):
        validate_image_bytes(b"not-an-image", "leaf.jpg")

    with pytest.raises(ValidationError):
        validate_image_bytes(_make_png_bytes(), "leaf.gif")

    with pytest.raises(ValidationError):
        validate_image_bytes(b"", "empty.png")


def test_safe_upload_save_and_delete(tmp_path):
    raw = _make_png_bytes()
    saved = save_uploaded_image(raw, "../../evil_name.png", uploads_dir=tmp_path)
    assert saved.parent == tmp_path.resolve()
    assert saved.is_file()

    assert delete_uploaded_image(str(saved), uploads_dir=tmp_path) is True
    assert not saved.exists()


def test_parse_class_label():
    crop, disease, healthy, key = parse_class_label("Tomato___Early_blight")
    assert crop == "Tomato"
    assert disease == "Early Blight"
    assert healthy is False
    assert key == "Tomato___Early_blight"

    crop2, disease2, healthy2, _ = parse_class_label("Potato___healthy")
    assert crop2 == "Potato"
    assert disease2 == "Healthy"
    assert healthy2 is True


def test_mask_contact_and_translations():
    assert "***" in mask_contact("+92 300 1234567")
    assert "@" in mask_contact("farmer@example.com")
    assert is_rtl("ur") is True
    assert is_rtl("en") is False
    assert t("app_title", "en") == "Smart Crop AI"
    assert t("app_title", "ur") != "Smart Crop AI"
