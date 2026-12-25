"""Reusable visual components and Plotly styling helpers for SmartPlate."""

from __future__ import annotations

import html
import streamlit as st

from src.config import PALETTE


BRAND_MARK_SVG = """
<svg width="30" height="30" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <rect width="32" height="32" rx="8" fill="#244C3A"/>
  <circle cx="16" cy="16" r="8.2" stroke="#F7F6F0" stroke-width="1.5"/>
  <path d="M16 10.6V16L19.6 18.2" stroke="#A8B8A0" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
""".strip()


def render_page_header(title: str, subtitle: str, eyebrow: str | None = None) -> None:
    """Render a consistent editorial page heading."""
    eyebrow_html = (
        f'<div class="sp-eyebrow">{html.escape(eyebrow)}</div>' if eyebrow else ""
    )
    st.markdown(
        f"""
        <div style="margin-bottom: 0.4rem;">
          {eyebrow_html}
          <h1 class="sp-page-title">{html.escape(title)}</h1>
          <p class="sp-page-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_data_source_notice(is_synthetic: bool, data_source: str = "synthetic") -> None:
    """Clearly label whether active outputs originate from synthetic or user-provided data."""
    if is_synthetic:
        st.markdown(
            """
            <div class="sp-notice">
              <strong>Synthetic demonstration data active.</strong>
              Real daily sales, attendance logs, and measured leftover weights are not yet available.
              Models and charts below are trained on a reproducible synthetic dataset anchored to the
              hostel menu template and are not validated on real cafeteria operations.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="sp-notice sp-notice-real">
              <strong>User-provided dataset active</strong> (source tag: <code>{html.escape(data_source)}</code>).
              Verify observation quality and measurement completeness before making operational decisions.
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_kpi_card(
    label: str,
    value: str,
    note: str = "",
    tone: str = "default",
) -> None:
    """Render a quiet, single-purpose KPI card matching the editorial palette."""
    tone_class = {
        "forest": "sp-kpi-value-forest",
        "terracotta": "sp-kpi-value-terra",
    }.get(tone, "")
    st.markdown(
        f"""
        <div class="sp-kpi-card">
          <div class="sp-kpi-label">{html.escape(label)}</div>
          <div class="sp-kpi-value {tone_class}">{html.escape(value)}</div>
          <div class="sp-kpi-note">{html.escape(note)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_editorial_note(title: str, body: str) -> None:
    """Render a concise narrative recommendation block with a thin forest accent rule."""
    st.markdown(
        f"""
        <div class="sp-editorial-note">
          <div class="sp-editorial-note-title">{html.escape(title)}</div>
          <div class="sp-editorial-note-body">{html.escape(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_chart_theme(fig, title: str | None = None, height: int = 340):
    """Apply consistent SmartPlate colors, typography, and spacing to a Plotly figure."""
    fig.update_layout(
        title=(
            dict(
                text=title,
                font=dict(family="Playfair Display, Georgia, serif", size=16, color=PALETTE["text"]),
                x=0.0,
                xanchor="left",
                y=0.96,
            )
            if title
            else None
        ),
        height=height,
        paper_bgcolor=PALETTE["surface"],
        plot_bgcolor=PALETTE["surface"],
        font=dict(family="Inter, sans-serif", size=12, color=PALETTE["text"]),
        margin=dict(l=44, r=20, t=52 if title else 28, b=44),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=11.5, color=PALETTE["text_muted"]),
            title=None,
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=PALETTE["border"],
        tickfont=dict(color=PALETTE["text_muted"], size=11),
        title_font=dict(color=PALETTE["text_muted"], size=12),
    )
    fig.update_yaxes(
        gridcolor="#F1EFE8",
        zerolinecolor=PALETTE["border"],
        linecolor="rgba(0,0,0,0)",
        tickfont=dict(color=PALETTE["text_muted"], size=11),
        title_font=dict(color=PALETTE["text_muted"], size=12),
    )
    return fig
