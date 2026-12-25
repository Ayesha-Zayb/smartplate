"""SmartPlate — Food Demand Forecasting and Waste Reduction System.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from pages.data_explorer import render_data_explorer
from pages.demand_studio import render_demand_studio
from pages.forecast_explorer import render_forecast_explorer
from pages.landing import render_landing
from pages.model_performance import render_model_performance
from pages.overview import render_overview
from pages.scenario_lab import render_scenario_lab
from pages.ui_components import BRAND_MARK_SVG
from pages.waste_insights import render_waste_insights
from src.config import DEFAULT_SAFETY_MARGIN_PCT, STYLES_PATH
from src.predict import artifacts_exist, load_metadata
from src.train import train_and_persist_models

st.set_page_config(
    page_title="SmartPlate — Food Demand Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Initializing SmartPlate forecasting models...")
def _ensure_models_ready() -> None:
    """Train initial demonstration models automatically on a fresh clone/cloud deploy."""
    if not artifacts_exist():
        train_and_persist_models(df=None, data_source_label="synthetic")


def _inject_styles() -> None:
    if STYLES_PATH.exists():
        css = STYLES_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


NAV_ITEMS = [
    ("Home", "Overview Group", render_landing),
    ("Overview", "Workspace", render_overview),
    ("Demand Studio", "Workspace", render_demand_studio),
    ("Forecast Explorer", "Workspace", render_forecast_explorer),
    ("Waste Insights", "Workspace", render_waste_insights),
    ("Scenario Lab", "Workspace", render_scenario_lab),
    ("Model Performance", "Analysis", render_model_performance),
    ("Data Explorer", "Analysis", render_data_explorer),
]


def _render_sidebar(current_page: str) -> None:
    with st.sidebar:
        st.markdown(
            f"""
            <div class="sp-sidebar-brand">
              {BRAND_MARK_SVG}
              <div>
                <div class="sp-brand-title">SmartPlate</div>
                <div class="sp-brand-sub">Food Demand Intelligence</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Navigation grouped cleanly
        last_group = None
        for page_name, group_name, _ in NAV_ITEMS:
            if group_name != last_group and group_name != "Overview Group":
                st.markdown(f'<div class="sp-nav-group-label">{group_name}</div>', unsafe_allow_html=True)
                last_group = group_name

            is_active = current_page == page_name
            if st.button(
                page_name,
                key=f"nav_{page_name}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["current_page"] = page_name
                st.rerun()

        ready = artifacts_exist()
        metadata = load_metadata() if ready else None
        status_dot = "sp-dot-ready" if ready else "sp-dot-warn"
        status_text = (
            f"{metadata['best_model_name']}"
            if metadata
            else "No trained model"
        )
        data_text = (
            "Synthetic demo data"
            if (metadata and metadata.get("is_synthetic", True))
            else ("User-provided data" if metadata else "Dataset missing")
        )

        st.markdown(
            f"""
            <div class="sp-sidebar-footer">
              <div style="display:flex; align-items:center; gap:0.42rem; margin-bottom:0.25rem;">
                <span class="sp-status-dot {status_dot}"></span>
                <span style="color:#292D29; font-weight:500;">{status_text}</span>
              </div>
              <div>{data_text}</div>
              <div style="margin-top:0.55rem;">Better planning. Less waste.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    _inject_styles()
    _ensure_models_ready()

    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "Home"
    if "safety_margin_pct" not in st.session_state:
        st.session_state["safety_margin_pct"] = DEFAULT_SAFETY_MARGIN_PCT

    current_page = st.session_state["current_page"]

    # Hide sidebar on landing screen so the introduction feels calm and spacious
    if current_page == "Home":
        st.markdown(
            """
            <style>
              [data-testid="stSidebar"], [data-testid="collapsedControl"] {
                display: none !important;
              }
            </style>
            """,
            unsafe_allow_html=True,
        )
        render_landing()
        return

    _render_sidebar(current_page)

    page_map = {name: handler for name, _, handler in NAV_ITEMS}
    handler = page_map.get(current_page, render_overview)
    handler()


if __name__ == "__main__":
    main()
