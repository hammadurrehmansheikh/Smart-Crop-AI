"""Searchable Bilingual Disease Information Center."""

from __future__ import annotations

import html
import streamlit as st

from config import SUPPORTED_CROPS
from database.db import list_diseases
from utils.translations import is_rtl, t
from utils.ui_components import render_hero_banner, render_safety_notice, render_status_badge


def render(lang: str = "en") -> None:
    """Render the searchable Disease Information Center."""
    render_hero_banner(t("disease_center_title", lang), t("disease_center_subtitle", lang), lang)

    f_col1, f_col2, f_col3 = st.columns([2, 1, 1])
    with f_col1:
        search_query = st.text_input(
            t("search_diseases", lang),
            placeholder=t("search_diseases", lang),
        )
    with f_col2:
        crop_options = ["All"] + list(SUPPORTED_CROPS.keys())
        crop_filter = st.selectbox(t("filter_crop", lang), options=crop_options)
    with f_col3:
        status_options = {
            t("all", lang): None,
            t("healthy", lang): True,
            t("infected", lang): False,
        }
        selected_status = st.selectbox(t("filter_status", lang), options=list(status_options.keys()))
        healthy_filter = status_options[selected_status]

    diseases = list_diseases(
        crop_filter=crop_filter,
        search_query=search_query,
        healthy_filter=healthy_filter,
    )

    if not diseases:
        st.info("No matching disease records found for the selected filters.")
        return

    st.caption(f"Showing {len(diseases)} knowledge base entries.")

    for disease in diseases:
        title_crop = disease.crop_name_ur if lang == "ur" else disease.crop_name
        title_dis = disease.disease_name_ur if lang == "ur" else disease.disease_name
        badge_text = t("healthy", lang) if disease.is_healthy else t("infected", lang)

        with st.expander(f"{title_crop} — {title_dis} ({badge_text})", expanded=False):
            badge_html = render_status_badge(
                badge_text,
                kind="healthy" if disease.is_healthy else "infected",
            )
            st.markdown(badge_html, unsafe_allow_html=True)

            en_col, ur_col = st.columns(2, gap="large")
            with en_col:
                st.markdown(
                    f"""
                    <div class="agri-card">
                        <div class="agri-card-header">{html.escape(disease.crop_name)} — {html.escape(disease.disease_name)}</div>
                        <p><strong>Explanation:</strong> {html.escape(disease.explanation_en)}</p>
                        <p><strong>Symptoms:</strong> {html.escape(disease.symptoms_en)}</p>
                        <p><strong>Causes:</strong> {html.escape(disease.causes_en)}</p>
                        <p><strong>Prevention:</strong> {html.escape(disease.prevention_en)}</p>
                        <p><strong>Organic Treatment:</strong> {html.escape(disease.organic_treatment_en)}</p>
                        <p><strong>Chemical Treatment Guidance:</strong> {html.escape(disease.chemical_treatment_en)}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with ur_col:
                st.markdown(
                    f"""
                    <div class="agri-card rtl-block">
                        <div class="agri-card-header">{html.escape(disease.crop_name_ur)} — {html.escape(disease.disease_name_ur)}</div>
                        <p><strong>وضاحت:</strong> {html.escape(disease.explanation_ur)}</p>
                        <p><strong>علامات:</strong> {html.escape(disease.symptoms_ur)}</p>
                        <p><strong>وجوہات:</strong> {html.escape(disease.causes_ur)}</p>
                        <p><strong>بچاؤ کے طریقے:</strong> {html.escape(disease.prevention_ur)}</p>
                        <p><strong>نامیاتی علاج:</strong> {html.escape(disease.organic_treatment_ur)}</p>
                        <p><strong>کیمیائی علاج کی رہنمائی:</strong> {html.escape(disease.chemical_treatment_ur)}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            warning_text = disease.safety_warning_ur if lang == "ur" else disease.safety_warning_en
            render_safety_notice(t("safety_warning_title", lang), warning_text, lang=lang)
