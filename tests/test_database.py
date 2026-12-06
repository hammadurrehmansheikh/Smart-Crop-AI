"""Unit tests for SQLAlchemy models, CRUD operations, and analytics."""

from __future__ import annotations

import pytest

from database.db import (
    check_database_status,
    create_farmer,
    create_scan_log,
    delete_farmer,
    delete_scan_log,
    find_matching_disease,
    get_dashboard_metrics,
    get_farmer_stats,
    init_db,
    list_diseases,
    list_farmers,
    list_scan_logs,
    update_farmer,
)
from utils.validators import ValidationError


@pytest.fixture()
def temp_db(tmp_path):
    db_file = tmp_path / "test_smart_crop.db"
    init_db(f"sqlite:///{db_file.as_posix()}")
    return db_file


def test_database_seed_and_status(temp_db):
    status = check_database_status()
    assert status["connected"] is True
    assert status["diseases_count"] >= 16

    tomato_diseases = list_diseases(crop_filter="Tomato")
    assert len(tomato_diseases) >= 5
    assert all(d.crop_name == "Tomato" for d in tomato_diseases)

    search_hits = list_diseases(search_query="Blight")
    assert len(search_hits) >= 4


def test_farmer_crud_and_validation(temp_db):
    farmer = create_farmer("Hammad Khan", "+92 300 1234567", "Multan", preferred_language="ur")
    assert farmer.id is not None
    assert farmer.preferred_language == "ur"

    farmers = list_farmers()
    assert len(farmers) == 1

    updated = update_farmer(farmer.id, "Hammad Khan", "hammad@example.com", "Lahore", "en")
    assert updated.region == "Lahore"
    assert updated.preferred_language == "en"

    with pytest.raises(ValidationError):
        create_farmer("A", "invalid", "Lahore")

    assert delete_farmer(farmer.id) is True
    assert len(list_farmers()) == 0


def test_scan_log_lifecycle_and_metrics(temp_db, tmp_path):
    farmer = create_farmer("Ayesha Bibi", "+92 321 9876543", "Faisalabad")
    img_path = tmp_path / "leaf.jpg"
    img_path.write_bytes(b"fake-placeholder-for-db-test")

    s1 = create_scan_log(
        image_path=str(img_path),
        original_filename="leaf1.jpg",
        crop_name="Tomato",
        predicted_disease="Early Blight",
        is_healthy=False,
        confidence_score=94.5,
        disease_key="Tomato___Early_blight",
        top_predictions=[{"crop_name": "Tomato", "disease_name": "Early Blight", "confidence": 94.5}],
        model_architecture="MobileNetV2",
        farmer_id=farmer.id,
    )
    s2 = create_scan_log(
        image_path=str(img_path),
        original_filename="leaf2.jpg",
        crop_name="Potato",
        predicted_disease="Healthy",
        is_healthy=True,
        confidence_score=98.2,
        disease_key="Potato___healthy",
        farmer_id=farmer.id,
    )

    metrics = get_dashboard_metrics()
    assert metrics["total_scans"] == 2
    assert metrics["healthy_scans"] == 1
    assert metrics["infected_scans"] == 1
    assert metrics["top_diseases"][0]["disease"] == "Early Blight"

    logs = list_scan_logs()
    assert len(logs) == 2
    assert "***" in logs[0]["farmer_contact_masked"]

    stats = get_farmer_stats(farmer.id)
    assert stats["total_scans"] == 2

    assert delete_scan_log(s1.id, remove_image_file=False) is True
    assert delete_scan_log(s2.id, remove_image_file=False) is True
    assert get_dashboard_metrics()["total_scans"] == 0


def test_disease_matching(temp_db):
    match = find_matching_disease("Wheat", "Leaf Rust", is_healthy=False)
    assert match is not None
    assert "پکسینیا" in match.causes_ur
