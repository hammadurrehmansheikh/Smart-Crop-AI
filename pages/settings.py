"""Settings & System Diagnostics page."""

from __future__ import annotations

import html
import streamlit as st

from ai.predict import get_model_status
from config import APP_NAME, APP_VERSION, SUPPORTED_CROPS, TAGLINE_EN, TAGLINE_UR
from database.db import check_database_status
from iot.arduino_sensors import ArduinoSensorBridge
from utils.translations import t
from utils.ui_components import render_hero_banner, render_status_badge


def render(lang: str = "en") -> None:
    """Render the Settings, Language, Model, DB, and IoT diagnostics page."""
    render_hero_banner(t("settings_title", lang), t("settings_subtitle", lang), lang)

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown(f"#### {t('language', lang)}")
        chosen_lang = st.radio(
            "Select Interface Language / زبان منتخب کریں",
            options=["en", "ur"],
            index=0 if st.session_state.get("language", "en") == "en" else 1,
            format_func=lambda code: "English" if code == "en" else "اردو (Urdu)",
            horizontal=True,
        )
        if chosen_lang != st.session_state.get("language"):
            st.session_state.language = chosen_lang
            st.rerun()

        st.markdown(f"#### {t('app_info', lang)}")
        st.markdown(
            f"""
            <div class="agri-card">
                <div class="agri-card-header">{html.escape(APP_NAME)} v{html.escape(APP_VERSION)}</div>
                <p><strong>English Tagline:</strong> {html.escape(TAGLINE_EN)}</p>
                <p class="rtl-block"><strong>اردو تعارف:</strong> {html.escape(TAGLINE_UR)}</p>
                <p><strong>Supported Crops:</strong> {', '.join(SUPPORTED_CROPS.keys())}</p>
                <p><strong>AI Architecture:</strong> MobileNetV2 Transfer Learning / Custom CNN (TensorFlow & Keras)</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(f"#### {t('model_status', lang)}")
        m_status = get_model_status()
        m_badge = render_status_badge(
            t("ready", lang) if m_status["is_ready"] else t("not_trained", lang),
            kind="healthy" if m_status["is_ready"] else "warning",
        )
        acc_text = (
            f"{m_status['test_accuracy']}%"
            if m_status["test_accuracy"] is not None
            else "Not evaluated yet"
        )
        st.markdown(
            f"""
            <div class="agri-card">
                <div class="agri-card-header">Keras Model Diagnostics &nbsp; {m_badge}</div>
                <p><strong>Model Path:</strong> <code>{html.escape(m_status['model_path'])}</code></p>
                <p><strong>Architecture:</strong> {html.escape(str(m_status['architecture']))}</p>
                <p><strong>Classes Loaded:</strong> {m_status['classes_count']}</p>
                <p><strong>Measured Test Accuracy:</strong> {html.escape(acc_text)}</p>
                <p><strong>Status Note:</strong> {html.escape(m_status['reason'] or 'Model loaded and ready for inference.')}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(f"#### {t('db_status', lang)}")
        db_status = check_database_status()
        db_badge = render_status_badge(
            t("connected", lang) if db_status["connected"] else t("disconnected", lang),
            kind="healthy" if db_status["connected"] else "infected",
        )
        st.markdown(
            f"""
            <div class="agri-card">
                <div class="agri-card-header">SQLAlchemy ORM Diagnostics &nbsp; {db_badge}</div>
                <p><strong>Backend Driver:</strong> {html.escape(db_status['backend'])}</p>
                <p><strong>Registered Farmers:</strong> {db_status['farmers_count']}</p>
                <p><strong>Disease Knowledge Entries:</strong> {db_status['diseases_count']}</p>
                <p><strong>Logged Scans:</strong> {db_status['scans_count']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(f"#### {t('iot_module', lang)}")
    iot_bridge = ArduinoSensorBridge()
    iot_info = iot_bridge.get_module_status()
    st.markdown(
        f"""
        <div class="agri-card">
            <div class="agri-card-header">Arduino Hardware Integration Bridge (Optional / Hardware-Independent)</div>
            <p><strong>Supported Sensors:</strong> Soil Moisture Sensor (Analog), HC-SR04 Ultrasonic Sensor (Canopy / Tank Distance)</p>
            <p><strong>Serial Driver (pyserial) Available:</strong> {iot_info['serial_library_available']}</p>
            <p><strong>Core App Dependency:</strong> None — application operates 100% independently without hardware attached.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
