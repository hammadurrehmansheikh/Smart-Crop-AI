"""AI Disease Detection page with real Keras inference and treatment lookup."""

from __future__ import annotations

import html
import io
from typing import Optional

import pandas as pd
import streamlit as st
from PIL import Image

from ai.predict import CropDiseasePredictor, ModelNotReadyError, get_model_status
from config import RAW_DATA_DIR
from database.db import (
    create_scan_log,
    find_matching_disease,
    get_disease_by_key,
    list_farmers,
)
from utils.helpers import save_uploaded_image
from utils.translations import is_rtl, t
from utils.ui_components import render_hero_banner, render_safety_notice, render_status_badge
from utils.validators import ValidationError, validate_image_bytes


@st.cache_resource(show_spinner=False)
def _get_cached_predictor(model_path_str: str) -> CropDiseasePredictor:
    predictor = CropDiseasePredictor()
    predictor.load()
    return predictor


def render(lang: str = "en") -> None:
    """Render the AI Disease Detection page."""
    render_hero_banner(t("detection_title", lang), t("detection_subtitle", lang), lang)

    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0
    if "last_detection_result" not in st.session_state:
        st.session_state.last_detection_result = None

    model_status = get_model_status()

    if not model_status["is_ready"]:
        st.error(f"### {t('model_missing_title', lang)}\n{t('model_missing_desc', lang)}")
        st.markdown(
            f"""
            <div class="agri-card">
                <div class="agri-card-header">Model Training Setup Instructions</div>
                <p><strong>Expected Model Path:</strong> <code>{html.escape(model_status['model_path'])}</code></p>
                <p><strong>Expected Dataset Directory:</strong> <code>{html.escape(str(RAW_DATA_DIR))}</code></p>
                <ol>
                    <li>Download the <strong>PlantVillage dataset</strong> (and optional Wheat/Cotton leaf disease datasets).</li>
                    <li>Extract class folders (e.g., <code>Tomato___Early_blight</code>, <code>Potato___Late_blight</code>) into <code>data/raw/</code>.</li>
                    <li>Run training in your terminal: <code>python -m ai.train --data-dir data/raw --arch mobilenetv2 --epochs 15</code></li>
                    <li>Reload this page once training finishes to run live AI leaf diagnostics.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    farmers = list_farmers()
    farmer_options: dict[str, Optional[int]] = {t("guest_farmer", lang): None}
    for farmer in farmers:
        farmer_options[f"{farmer.name} ({farmer.region})"] = farmer.id

    col_left, col_right = st.columns([1.05, 1.25], gap="large")

    with col_left:
        selected_farmer_label = st.selectbox(
            t("select_farmer", lang),
            options=list(farmer_options.keys()),
        )
        selected_farmer_id = farmer_options[selected_farmer_label]

        uploaded_file = st.file_uploader(
            t("upload_prompt", lang),
            type=["jpg", "jpeg", "png"],
            key=f"leaf_uploader_{st.session_state.uploader_key}",
        )

        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            try:
                width, height, fmt = validate_image_bytes(file_bytes, uploaded_file.name)
                preview_img = Image.open(io.BytesIO(file_bytes))
                st.image(
                    preview_img,
                    caption=f"{uploaded_file.name} ({width}x{height}, {fmt})",
                    use_container_width=True,
                )
            except ValidationError as exc:
                st.error(str(exc))
                uploaded_file = None

        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            analyze_clicked = st.button(
                t("analyze_btn", lang),
                type="primary",
                disabled=(uploaded_file is None),
                use_container_width=True,
            )
        with btn_col2:
            if st.button(t("clear_btn", lang), use_container_width=True):
                st.session_state.uploader_key += 1
                st.session_state.last_detection_result = None
                st.rerun()

        if analyze_clicked and uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            try:
                with st.spinner("Running MobileNetV2 / CNN inference..."):
                    predictor = _get_cached_predictor(model_status["model_path"])
                    result = predictor.predict_bytes(file_bytes, filename=uploaded_file.name, top_k=3)
                    saved_path = save_uploaded_image(file_bytes, uploaded_file.name)

                    top_preds_payload = [
                        {
                            "crop_name": item.crop_name,
                            "disease_name": item.disease_name,
                            "disease_key": item.disease_key,
                            "is_healthy": item.is_healthy,
                            "confidence": item.confidence,
                        }
                        for item in result.top_predictions
                    ]

                    scan_record = create_scan_log(
                        image_path=str(saved_path),
                        original_filename=uploaded_file.name,
                        crop_name=result.crop_name,
                        predicted_disease=result.disease_name,
                        is_healthy=result.is_healthy,
                        confidence_score=result.confidence,
                        disease_key=result.disease_key,
                        top_predictions=top_preds_payload,
                        model_architecture=result.model_architecture,
                        farmer_id=selected_farmer_id,
                    )
                    st.session_state.last_detection_result = {
                        "scan_uid": scan_record.scan_uid,
                        "result": result,
                    }
            except (ValidationError, ModelNotReadyError) as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"An unexpected error occurred during analysis: {exc}")

    with col_right:
        stored = st.session_state.last_detection_result
        if stored is None:
            st.markdown(
                """
                <div class="agri-card">
                    <div class="agri-card-header">Diagnostic Output Panel</div>
                    <p>Upload a clear photograph of a single crop leaf against a clean background and click <strong>Analyze Leaf Image</strong>.</p>
                    <ul>
                        <li>Supported formats: JPG, JPEG, PNG (max 10 MB)</li>
                        <li>Outputs crop species, predicted condition, confidence percentage, top 3 classes, and bilingual treatment guidance.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        res = stored["result"]
        badge_html = render_status_badge(
            t("healthy", lang) if res.is_healthy else t("infected", lang),
            kind="healthy" if res.is_healthy else "infected",
        )
        rtl_cls = " rtl-block" if is_rtl(lang) else ""

        st.markdown(
            f"""
            <div class="agri-card{rtl_cls}">
                <div class="agri-card-header">{t('scan_id', lang)}: {html.escape(stored['scan_uid'])}</div>
                <p><strong>{t('predicted_crop', lang)}:</strong> {html.escape(res.crop_name)}</p>
                <p><strong>{t('predicted_disease', lang)}:</strong> {html.escape(res.disease_name)}</p>
                <p><strong>{t('confidence', lang)}:</strong> {res.confidence:.2f}%</p>
                <p><strong>{t('status', lang)}:</strong> {badge_html}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(f"#### {t('top3_predictions', lang)}")
        top_df = pd.DataFrame(
            [
                {
                    t("predicted_crop", lang): item.crop_name,
                    t("predicted_disease", lang): item.disease_name,
                    f"{t('confidence', lang)} (%)": f"{item.confidence:.2f}%",
                }
                for item in res.top_predictions
            ]
        )
        st.dataframe(top_df, use_container_width=True, hide_index=True)

        # Lookup treatment recommendation in structured database
        disease_entry = get_disease_by_key(res.disease_key) or find_matching_disease(
            res.crop_name, res.disease_name, res.is_healthy
        )

        st.markdown(f"#### {t('treatment_guidance', lang)}")
        if disease_entry is None:
            st.info(
                "No exact knowledge base entry was found for this class in the local disease table. "
                "Consult a local agricultural specialist for tailored field treatment."
            )
        else:
            symptoms = disease_entry.symptoms_ur if lang == "ur" else disease_entry.symptoms_en
            causes = disease_entry.causes_ur if lang == "ur" else disease_entry.causes_en
            prevention = disease_entry.prevention_ur if lang == "ur" else disease_entry.prevention_en
            organic = disease_entry.organic_treatment_ur if lang == "ur" else disease_entry.organic_treatment_en
            chemical = disease_entry.chemical_treatment_ur if lang == "ur" else disease_entry.chemical_treatment_en
            warning = disease_entry.safety_warning_ur if lang == "ur" else disease_entry.safety_warning_en

            st.markdown(
                f"""
                <div class="agri-card{rtl_cls}">
                    <p><strong>{t('symptoms', lang)}:</strong> {html.escape(symptoms)}</p>
                    <p><strong>{t('causes', lang)}:</strong> {html.escape(causes)}</p>
                    <p><strong>{t('prevention', lang)}:</strong> {html.escape(prevention)}</p>
                    <p><strong>{t('organic_treatment', lang)}:</strong> {html.escape(organic)}</p>
                    <p><strong>{t('chemical_treatment', lang)}:</strong> {html.escape(chemical)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            render_safety_notice(t("safety_warning_title", lang), warning, lang=lang)
