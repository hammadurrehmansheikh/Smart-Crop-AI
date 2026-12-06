"""Home Dashboard page: KPIs, Plotly analytics, and recent scan activity."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ai.predict import get_model_status
from database.db import get_dashboard_metrics, list_scan_logs
from utils.helpers import format_timestamp
from utils.translations import t
from utils.ui_components import render_hero_banner, render_kpi_card


def render(lang: str = "en") -> None:
    """Render the Home Dashboard page."""
    render_hero_banner(t("dashboard_title", lang), t("dashboard_subtitle", lang), lang)

    model_status = get_model_status()
    if not model_status["is_ready"]:
        st.warning(
            f"**{t('model_missing_title', lang)}:** {model_status['reason']}"
        )

    metrics = get_dashboard_metrics()
    total = metrics["total_scans"]
    healthy = metrics["healthy_scans"]
    infected = metrics["infected_scans"]
    healthy_rate = f"{(healthy / total * 100):.1f}%" if total > 0 else "0.0%"

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi_card(t("total_scans", lang), str(total), variant="default", lang=lang)
    with col2:
        render_kpi_card(t("healthy_plants", lang), str(healthy), variant="leaf", lang=lang)
    with col3:
        render_kpi_card(t("infected_plants", lang), str(infected), variant="danger", lang=lang)
    with col4:
        render_kpi_card(t("healthy_rate", lang), healthy_rate, variant="default", lang=lang)

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    if total == 0:
        st.info(t("no_scans_yet", lang))
        return

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown(f"#### {t('health_distribution', lang)}")
        fig_donut = go.Figure(
            data=[
                go.Pie(
                    labels=[t("healthy", lang), t("infected", lang)],
                    values=[healthy, infected],
                    hole=0.55,
                    marker=dict(colors=["#16A34A", "#DC2626"]),
                    textinfo="label+percent",
                )
            ]
        )
        fig_donut.update_layout(
            margin=dict(l=20, r=20, t=20, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=330,
            showlegend=True,
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with chart_col2:
        st.markdown(f"#### {t('top_diseases', lang)}")
        top_diseases = metrics["top_diseases"]
        if top_diseases:
            df_dis = pd.DataFrame(top_diseases)
            fig_dis = px.bar(
                df_dis.sort_values("count", ascending=True),
                x="count",
                y="disease",
                orientation="h",
                color="count",
                color_continuous_scale=["#86EFAC", "#15803D", "#14532D"],
            )
            fig_dis.update_layout(
                margin=dict(l=10, r=20, t=20, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                coloraxis_showscale=False,
                xaxis_title="Detections",
                yaxis_title="",
                height=330,
            )
            st.plotly_chart(fig_dis, use_container_width=True)
        else:
            st.success("All recorded scans so far are healthy.")

    chart_col3, chart_col4 = st.columns(2)

    with chart_col3:
        st.markdown(f"#### {t('scans_by_crop', lang)}")
        crop_rows = metrics["crop_breakdown"]
        if crop_rows:
            df_crop = pd.DataFrame(crop_rows)
            df_crop["status"] = df_crop["is_healthy"].map(
                {True: t("healthy", lang), False: t("infected", lang)}
            )
            fig_crop = px.bar(
                df_crop,
                x="crop",
                y="count",
                color="status",
                barmode="stack",
                color_discrete_map={
                    t("healthy", lang): "#22C55E",
                    t("infected", lang): "#EF4444",
                },
            )
            fig_crop.update_layout(
                margin=dict(l=10, r=20, t=20, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis_title="",
                yaxis_title="Scans",
                height=320,
            )
            st.plotly_chart(fig_crop, use_container_width=True)

    with chart_col4:
        st.markdown(f"#### {t('scan_trend', lang)}")
        timeline = metrics["timeline"]
        if timeline:
            df_time = pd.DataFrame(timeline)
            fig_time = go.Figure()
            fig_time.add_trace(
                go.Scatter(
                    x=df_time["date"],
                    y=df_time["healthy"],
                    mode="lines+markers",
                    name=t("healthy", lang),
                    line=dict(color="#16A34A", width=2.5),
                )
            )
            fig_time.add_trace(
                go.Scatter(
                    x=df_time["date"],
                    y=df_time["infected"],
                    mode="lines+markers",
                    name=t("infected", lang),
                    line=dict(color="#DC2626", width=2.5),
                )
            )
            fig_time.update_layout(
                margin=dict(l=10, r=20, t=20, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=320,
                yaxis_title="Scans",
            )
            st.plotly_chart(fig_time, use_container_width=True)

    st.markdown(f"#### {t('recent_scans', lang)}")
    recent = list_scan_logs(limit=8)
    if recent:
        table_df = pd.DataFrame(
            [
                {
                    t("scan_id", lang): r["scan_uid"],
                    t("predicted_crop", lang): r["crop_name"],
                    t("predicted_disease", lang): r["predicted_disease"],
                    t("status", lang): t("healthy", lang) if r["is_healthy"] else t("infected", lang),
                    f"{t('confidence', lang)} (%)": f"{r['confidence_score']:.1f}%",
                    t("farmer", lang): r["farmer_name"],
                    t("date_time", lang): format_timestamp(r["created_at"]),
                }
                for r in recent
            ]
        )
        st.dataframe(table_df, use_container_width=True, hide_index=True)
