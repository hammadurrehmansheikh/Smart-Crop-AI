"""Reusable Streamlit HTML/CSS UI components with English/Urdu RTL support."""

from __future__ import annotations

import html
import streamlit as st

from utils.translations import is_rtl


def render_hero_banner(title: str, subtitle: str, lang: str = "en") -> None:
    """Render a clean agricultural hero header banner."""
    rtl_cls = " rtl-block" if is_rtl(lang) else ""
    st.markdown(
        f"""
        <div class="hero-banner{rtl_cls}">
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, variant: str = "default", lang: str = "en") -> None:
    """Render a styled KPI summary card."""
    variant_cls = ""
    if variant == "danger":
        variant_cls = " kpi-danger"
    elif variant == "leaf":
        variant_cls = " kpi-leaf"

    rtl_cls = " rtl-block" if is_rtl(lang) else ""
    st.markdown(
        f"""
        <div class="kpi-card{variant_cls}{rtl_cls}">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(str(value))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_badge(text: str, kind: str = "healthy") -> str:
    """Return HTML span for a semantic status pill."""
    cls_map = {
        "healthy": "badge-healthy",
        "infected": "badge-infected",
        "warning": "badge-warning",
    }
    css_cls = cls_map.get(kind, "badge-warning")
    return f'<span class="status-badge {css_cls}">{html.escape(text)}</span>'


def render_safety_notice(title: str, message: str, lang: str = "en") -> None:
    """Render a prominent agricultural safety & label verification warning."""
    rtl_cls = " rtl-block" if is_rtl(lang) else ""
    st.markdown(
        f"""
        <div class="safety-box{rtl_cls}">
            <strong>{html.escape(title)}:</strong> {html.escape(message)}
        </div>
        """,
        unsafe_allow_html=True,
    )
