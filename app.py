"""Smart Crop AI - Main Streamlit Application Entry Point."""

from __future__ import annotations

from pathlib import Path
import streamlit as st

from ai.predict import get_model_status
from config import APP_NAME, ASSETS_DIR
from database.db import check_database_status, init_db
from pages import (
    dashboard,
    detection,
    disease_center,
    farmer_profile,
    history,
    settings,
    supported_crops,
)
from utils.translations import is_rtl, t

st.set_page_config(
    page_title=APP_NAME,
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_css() -> None:
    css_path: Path = ASSETS_DIR / "style.css"
    if css_path.is_file():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def _init_app_state() -> None:
    if "db_initialized" not in st.session_state:
        init_db()
        st.session_state.db_initialized = True
    if "language" not in st.session_state:
        st.session_state.language = "en"
    if "current_page" not in st.session_state:
        st.session_state.current_page = "dashboard"


def main() -> None:
    _load_css()
    _init_app_state()

    lang = st.session_state.language

    nav_items = [
        ("dashboard", t("nav_dashboard", lang), dashboard.render),
        ("detection", t("nav_detection", lang), detection.render),
        ("crops", t("nav_crops", lang), supported_crops.render),
        ("disease_center", t("nav_disease_center", lang), disease_center.render),
        ("history", t("nav_history", lang), history.render),
        ("profile", t("nav_profile", lang), farmer_profile.render),
        ("settings", t("nav_settings", lang), settings.render),
    ]

    with st.sidebar:
        brand_cls = "rtl-block" if is_rtl(lang) else ""
        st.markdown(
            f"""
            <div class="{brand_cls}" style="padding: 0.35rem 0 0.9rem 0; border-bottom: 1px solid rgba(255,255,255,0.16); margin-bottom: 1rem;">
                <div style="font-size: 1.35rem; font-weight: 700; color: #FFFFFF;">{t('app_title', lang)}</div>
                <div style="font-size: 0.8rem; color: #BBF7D0; margin-top: 0.25rem;">{t('tagline', lang)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Quick language toggle
        lang_col1, lang_col2 = st.columns(2)
        with lang_col1:
            if st.button(
                "English",
                type="primary" if lang == "en" else "secondary",
                use_container_width=True,
                key="sidebar_lang_en",
            ):
                st.session_state.language = "en"
                st.rerun()
        with lang_col2:
            if st.button(
                "اردو",
                type="primary" if lang == "ur" else "secondary",
                use_container_width=True,
                key="sidebar_lang_ur",
            ):
                st.session_state.language = "ur"
                st.rerun()

        st.markdown(
            f"<div style='font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em; color: #86EFAC; margin: 0.9rem 0 0.45rem 0;'>{t('navigation', lang)}</div>",
            unsafe_allow_html=True,
        )

        for page_key, label, _ in nav_items:
            is_active = st.session_state.current_page == page_key
            if st.button(
                label,
                key=f"nav_btn_{page_key}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state.current_page = page_key
                st.rerun()

        # Compact system readiness indicators
        model_info = get_model_status()
        db_info = check_database_status()
        model_state = t("ready", lang) if model_info["is_ready"] else t("not_trained", lang)
        db_state = t("connected", lang) if db_info["connected"] else t("disconnected", lang)

        st.markdown(
            f"""
            <div style="margin-top: 1.4rem; padding-top: 0.85rem; border-top: 1px solid rgba(255,255,255,0.16); font-size: 0.82rem;">
                <div style="color: #86EFAC; font-weight: 600; margin-bottom: 0.35rem;">{t('system_status', lang)}</div>
                <div>{t('ai_model', lang)}: <strong>{model_state}</strong></div>
                <div>{t('database', lang)}: <strong>{db_state}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Render active page
    page_lookup = {key: fn for key, _, fn in nav_items}
    render_fn = page_lookup.get(st.session_state.current_page, dashboard.render)
    render_fn(lang=lang)


if __name__ == "__main__":
    main()
