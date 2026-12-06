"""Supported Crops page displaying configured crops and extensible architecture."""

from __future__ import annotations

import html
import streamlit as st

from config import SUPPORTED_CROPS
from database.db import list_diseases
from utils.translations import is_rtl, t
from utils.ui_components import render_hero_banner


def render(lang: str = "en") -> None:
    """Render the Supported Crops page."""
    render_hero_banner(t("crops_title", lang), t("crops_subtitle", lang), lang)

    all_diseases = list_diseases()
    cols = st.columns(2)

    for idx, (crop_key, crop_def) in enumerate(SUPPORTED_CROPS.items()):
        crop_diseases = [d for d in all_diseases if d.crop_name.lower() == crop_key.lower()]
        disease_names = [
            (d.disease_name_ur if lang == "ur" else d.disease_name)
            for d in crop_diseases
        ]
        crop_title = crop_def.name_ur if lang == "ur" else crop_def.name_en
        crop_desc = crop_def.description_ur if lang == "ur" else crop_def.description_en
        rtl_cls = " rtl-block" if is_rtl(lang) else ""

        with cols[idx % 2]:
            diseases_html = "".join(f"<li>{html.escape(name)}</li>" for name in disease_names)
            st.markdown(
                f"""
                <div class="agri-card{rtl_cls}">
                    <div class="agri-card-header">{html.escape(crop_title)} ({html.escape(crop_def.scientific_name)})</div>
                    <p>{html.escape(crop_desc)}</p>
                    <p><strong>Dataset Source:</strong> {html.escape(crop_def.dataset_source)}</p>
                    <p><strong>Tracked Classes ({len(disease_names)}):</strong></p>
                    <ul>{diseases_html}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="agri-card">
            <div class="agri-card-header">Extensibility: Adding New Crops</div>
            <p>Smart Crop AI uses a registry-driven crop architecture in <code>config.py</code> and normalized folder-per-class dataset discovery in <code>ai/preprocessing.py</code>:</p>
            <ol>
                <li>Add a <code>CropDefinition</code> entry to <code>SUPPORTED_CROPS</code> in <code>config.py</code>.</li>
                <li>Add matching bilingual disease entries in <code>database/seed.py</code>.</li>
                <li>Place labeled training images under <code>data/raw/&lt;Crop&gt;___&lt;Disease&gt;/</code> and re-run <code>python -m ai.train</code>.</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )
