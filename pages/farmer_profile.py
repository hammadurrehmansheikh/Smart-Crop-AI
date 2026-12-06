"""Farmer Profile page with validated registration, privacy masking, and scan summary."""

from __future__ import annotations

import html
import pandas as pd
import streamlit as st

from database.db import (
    create_farmer,
    delete_farmer,
    get_farmer_stats,
    list_farmers,
    update_farmer,
)
from utils.helpers import format_timestamp
from utils.translations import is_rtl, t
from utils.ui_components import render_hero_banner, render_kpi_card
from utils.validators import ValidationError, mask_contact


def render(lang: str = "en") -> None:
    """Render the Farmer Profile page."""
    render_hero_banner(t("profile_title", lang), t("profile_subtitle", lang), lang)

    left_col, right_col = st.columns([1, 1.35], gap="large")

    with left_col:
        st.markdown("#### Register New Farmer")
        with st.form("create_farmer_form", clear_on_submit=True):
            name = st.text_input(t("farmer_name", lang), max_chars=120, placeholder="e.g., Muhammad Ali")
            contact = st.text_input(t("contact_info", lang), max_chars=60, placeholder="+92 300 1234567 or email")
            region = st.text_input(t("region", lang), max_chars=120, placeholder="e.g., Multan, Punjab")
            pref_lang = st.selectbox(
                t("language", lang),
                options=["en", "ur"],
                format_func=lambda x: "English" if x == "en" else "اردو (Urdu)",
            )
            submitted = st.form_submit_button(t("save_profile", lang), type="primary", use_container_width=True)

            if submitted:
                try:
                    created = create_farmer(
                        name=name,
                        contact=contact,
                        region=region,
                        preferred_language=pref_lang,
                    )
                    st.session_state.active_farmer_id = created.id
                    st.success(f"Profile created for {created.name}.")
                    st.rerun()
                except ValidationError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Could not save farmer profile: {exc}")

    with right_col:
        farmers = list_farmers()
        if not farmers:
            st.info("No farmer profiles registered yet. Create one using the form on the left.")
            return

        farmer_labels = {f"{f.name} — {f.region} (ID #{f.id})": f for f in farmers}
        selected_label = st.selectbox("Active Farmer Profile", options=list(farmer_labels.keys()))
        farmer = farmer_labels[selected_label]
        st.session_state.active_farmer_id = farmer.id

        stats = get_farmer_stats(farmer.id)
        rtl_cls = " rtl-block" if is_rtl(lang) else ""
        st.markdown(
            f"""
            <div class="agri-card{rtl_cls}">
                <div class="agri-card-header">{html.escape(farmer.name)}</div>
                <p><strong>{t('region', lang)}:</strong> {html.escape(farmer.region)}</p>
                <p><strong>{t('contact_info', lang)} (Masked):</strong> {html.escape(mask_contact(farmer.contact))}</p>
                <p><strong>Preferred Language:</strong> {'Urdu' if farmer.preferred_language == 'ur' else 'English'}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        k1, k2, k3 = st.columns(3)
        with k1:
            render_kpi_card(t("total_scans", lang), str(stats["total_scans"]), lang=lang)
        with k2:
            render_kpi_card(t("healthy_plants", lang), str(stats["healthy_scans"]), variant="leaf", lang=lang)
        with k3:
            render_kpi_card(t("infected_plants", lang), str(stats["infected_scans"]), variant="danger", lang=lang)

        with st.expander("Edit or Delete Selected Profile"):
            with st.form(f"edit_farmer_{farmer.id}"):
                new_name = st.text_input(t("farmer_name", lang), value=farmer.name)
                new_contact = st.text_input(t("contact_info", lang), value=farmer.contact)
                new_region = st.text_input(t("region", lang), value=farmer.region)
                new_lang = st.selectbox(
                    t("language", lang),
                    options=["en", "ur"],
                    index=1 if farmer.preferred_language == "ur" else 0,
                )
                upd_col, del_col = st.columns(2)
                with upd_col:
                    update_btn = st.form_submit_button("Update Profile", use_container_width=True)
                with del_col:
                    delete_btn = st.form_submit_button("Delete Profile", use_container_width=True)

                if update_btn:
                    try:
                        update_farmer(farmer.id, new_name, new_contact, new_region, new_lang)
                        st.success("Farmer profile updated.")
                        st.rerun()
                    except ValidationError as exc:
                        st.error(str(exc))

                if delete_btn:
                    if delete_farmer(farmer.id):
                        st.session_state.active_farmer_id = None
                        st.success("Farmer profile deleted. Associated scans were anonymized.")
                        st.rerun()

        st.markdown(f"#### {t('recent_activity', lang)}")
        recent = stats["recent_scans"]
        if not recent:
            st.caption("No scans recorded under this farmer profile yet.")
        else:
            df_act = pd.DataFrame(
                [
                    {
                        t("scan_id", lang): s.scan_uid,
                        t("predicted_crop", lang): s.crop_name,
                        t("predicted_disease", lang): s.predicted_disease,
                        t("status", lang): t("healthy", lang) if s.is_healthy else t("infected", lang),
                        f"{t('confidence', lang)} (%)": f"{s.confidence_score:.1f}%",
                        t("date_time", lang): format_timestamp(s.created_at),
                    }
                    for s in recent
                ]
            )
            st.dataframe(df_act, use_container_width=True, hide_index=True)
