"""Automated Streamlit UI tests across all 7 pages in English and Urdu."""

from __future__ import annotations

from pathlib import Path
from streamlit.testing.v1 import AppTest

from database.db import configure_database


def test_streamlit_all_pages_english_and_urdu(tmp_path, monkeypatch):
    db_file = tmp_path / "ui_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    monkeypatch.setenv("SMART_CROP_DATABASE_URL", db_url)
    configure_database(db_url)

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception

    # Navigate across all pages using sidebar navigation keys
    page_keys = [
        "nav_btn_detection",
        "nav_btn_crops",
        "nav_btn_disease_center",
        "nav_btn_history",
        "nav_btn_profile",
        "nav_btn_settings",
        "nav_btn_dashboard",
    ]
    for btn_key in page_keys:
        at.sidebar.button(key=btn_key).click().run()
        assert not at.exception, f"Exception on page {btn_key} in English"

    # Switch to Urdu and verify all pages render without error
    at.sidebar.button(key="sidebar_lang_ur").click().run()
    assert not at.exception

    for btn_key in page_keys:
        at.sidebar.button(key=btn_key).click().run()
        assert not at.exception, f"Exception on page {btn_key} in Urdu"
