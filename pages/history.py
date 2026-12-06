"""Scan History page: view previous diagnoses and manage saved records."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from config import SUPPORTED_CROPS
from database.db import delete_scan_log, list_farmers, list_scan_logs
from utils.helpers import format_timestamp
from utils.translations import is_rtl, t
from utils.ui_components import render_hero_banner, render_status_badge


def render(lang: str = "en") -> None:
    """Render the Scan History management page."""
    render_hero_banner(t("history_title", lang), t("history_subtitle", lang), lang)

    farmers = list_farmers()
    farmer_map = {t("all", lang): None}
    for f in farmers:
        farmer_map[f"{f.name} ({f.region})"] = f.id

    c1, c2, c3, c4 = st.columns([1.4, 1, 1, 1.2])
    with c1:
        search_q = st.text_input("Search Scan ID / Disease", placeholder="SCN-... or Blight")
    with c2:
        crop_filter = st.selectbox(t("filter_crop", lang), ["All"] + list(SUPPORTED_CROPS.keys()))
    with c3:
        status_filter = st.selectbox(t("filter_status", lang), ["All", "Healthy", "Infected"])
    with c4:
        farmer_choice = st.selectbox(t("farmer", lang), list(farmer_map.keys()))
        farmer_id = farmer_map[farmer_choice]

    records = list_scan_logs(
        crop_filter=crop_filter,
        status_filter=status_filter,
        search_query=search_q,
        farmer_id=farmer_id,
    )

    if not records:
        st.info(t("no_scans_yet", lang))
        return

    st.caption(f"Total matching records: {len(records)}")

    rtl_cls = " rtl-block" if is_rtl(lang) else ""
    for rec in records:
        badge_html = render_status_badge(
            t("healthy", lang) if rec["is_healthy"] else t("infected", lang),
            kind="healthy" if rec["is_healthy"] else "infected",
        )
        with st.container():
            col_img, col_info, col_action = st.columns([0.9, 2.4, 0.8], gap="medium")

            with col_img:
                img_file = Path(rec["image_path"])
                if img_file.is_file():
                    st.image(str(img_file), use_container_width=True)
                else:
                    st.caption("Image file unavailable")

            with col_info:
                st.markdown(
                    f"""
                    <div class="agri-card{rtl_cls}">
                        <div class="agri-card-header">{html.escape(rec['scan_uid'])} &nbsp; {badge_html}</div>
                        <p>
                            <strong>{t('predicted_crop', lang)}:</strong> {html.escape(rec['crop_name'])} |
                            <strong>{t('predicted_disease', lang)}:</strong> {html.escape(rec['predicted_disease'])} |
                            <strong>{t('confidence', lang)}:</strong> {rec['confidence_score']:.2f}%
                        </p>
                        <p>
                            <strong>{t('date_time', lang)}:</strong> {html.escape(format_timestamp(rec['created_at']))} |
                            <strong>{t('farmer', lang)}:</strong> {html.escape(rec['farmer_name'])}
                            ({html.escape(rec['farmer_region'])})
                        </p>
                        <p><small><strong>Stored Image:</strong> <code>{html.escape(rec['image_path'])}</code></small></p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with col_action:
                st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)
                if st.button(t("delete_record", lang), key=f"del_scan_{rec['id']}", use_container_width=True):
                    if delete_scan_log(rec["id"], remove_image_file=True):
                        st.success(f"Deleted {rec['scan_uid']}.")
                        st.rerun()
                    else:
                        st.error("Unable to delete record.")
