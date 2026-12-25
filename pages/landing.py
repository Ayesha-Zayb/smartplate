"""Landing experience establishing SmartPlate's editorial identity and readiness status."""

from __future__ import annotations

import streamlit as st

from pages.ui_components import BRAND_MARK_SVG
from src.data_loader import load_active_dataset
from src.predict import artifacts_exist, load_metadata


def render_landing() -> None:
    """Render a calm, intentional opening screen before entering the workspace."""
    ready = artifacts_exist()
    metadata = load_metadata() if ready else None

    status_dot = "sp-dot-ready" if ready else "sp-dot-warn"
    status_label = "Models ready" if ready else "Training required"

    st.markdown(
        f"""
        <div class="sp-landing-wrap">
          <div class="sp-landing-topbar">
            <div style="display:flex; align-items:center; gap:0.75rem;">
              {BRAND_MARK_SVG}
              <div>
                <div class="sp-brand-title" style="font-size:1.45rem;">SmartPlate</div>
                <div class="sp-brand-sub">Food Demand Intelligence</div>
              </div>
            </div>
            <div class="sp-status-pill">
              <span class="sp-status-dot {status_dot}"></span>
              <span>{status_label}</span>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([1.22, 0.92], gap="large")

    with left_col:
        st.markdown(
            """
            <div style="padding-top: 0.4rem;">
              <div class="sp-eyebrow">Better planning. Less waste.</div>
              <h1 class="sp-serif-h1">Good decisions start before the first meal.</h1>
              <p class="sp-landing-lead">
                Forecast demand. Plan preparation. Reduce unnecessary food waste.
                SmartPlate pairs an interpretable scikit-learn forecasting pipeline with a
                calm planning workspace built for university hostel kitchens.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        btn_a, btn_b, _ = st.columns([0.42, 0.44, 0.14], gap="small")
        with btn_a:
            if st.button("Enter Overview", type="primary", width="stretch"):
                st.session_state["current_page"] = "Overview"
                st.rerun()
        with btn_b:
            if st.button("Open Demand Studio", type="secondary", width="stretch"):
                st.session_state["current_page"] = "Demand Studio"
                st.rerun()

        st.markdown(
            """
            <p style="font-size:0.82rem; color:#777A70; margin-top:1.1rem; line-height:1.5;">
              BS Artificial Intelligence Final Project. Predictions are generated live from
              saved regression pipelines with transparent data-source labeling.
            </p>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        if metadata:
            best_name = metadata.get("best_model_name", "Not selected")
            best_metrics = metadata.get("models", {}).get(best_name, {}).get("metrics", {})
            data_origin = (
                "Synthetic demonstration"
                if metadata.get("is_synthetic", True)
                else f"User provided ({metadata.get('data_source')})"
            )
            split_summary = (
                f"{metadata.get('train_records', 0)} train / {metadata.get('test_records', 0)} test"
            )
            rmse_text = f"{best_metrics.get('rmse', 'N/A')} portions"
            mae_text = f"{best_metrics.get('mae', 'N/A')} portions"
        else:
            best_name = "Pending training"
            data_origin = "Unavailable"
            split_summary = "Run scripts/train_models.py"
            rmse_text = "Not evaluated"
            mae_text = "Not evaluated"

        try:
            df, _ = load_active_dataset()
            menu_days = int(df["day_of_week"].nunique()) if "day_of_week" in df.columns else 0
            menu_label = f"{menu_days}-day weekly menu cycle"
        except Exception:
            menu_label = "Hostel menu template"

        st.markdown(
            f"""
            <div class="sp-landing-summary">
              <div class="sp-eyebrow" style="margin-bottom:0.2rem;">Workspace Snapshot</div>
              <div style="font-family:'Playfair Display',Georgia,serif; font-size:1.25rem; color:#292D29; margin-bottom:0.85rem;">
                Current Forecasting Configuration
              </div>
              <div class="sp-landing-row">
                <span class="sp-landing-row-label">Selected model</span>
                <span class="sp-landing-row-val">{best_name}</span>
              </div>
              <div class="sp-landing-row">
                <span class="sp-landing-row-label">Holdout MAE</span>
                <span class="sp-landing-row-val">{mae_text}</span>
              </div>
              <div class="sp-landing-row">
                <span class="sp-landing-row-label">Holdout RMSE</span>
                <span class="sp-landing-row-val">{rmse_text}</span>
              </div>
              <div class="sp-landing-row">
                <span class="sp-landing-row-label">Validation split</span>
                <span class="sp-landing-row-val">{split_summary}</span>
              </div>
              <div class="sp-landing-row">
                <span class="sp-landing-row-label">Menu foundation</span>
                <span class="sp-landing-row-val">{menu_label}</span>
              </div>
              <div class="sp-landing-row">
                <span class="sp-landing-row-label">Active dataset</span>
                <span class="sp-landing-row-val">{data_origin}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="sp-pillar-grid">
          <div>
            <div class="sp-pillar-num">01</div>
            <div class="sp-pillar-title">Forecast from real pipelines</div>
            <div class="sp-pillar-desc">
              Linear Regression, Decision Tree, and Random Forest pipelines share identical
              feature engineering and preprocessing between training and inference.
            </div>
          </div>
          <div>
            <div class="sp-pillar-num">02</div>
            <div class="sp-pillar-title">Plan with explicit margins</div>
            <div class="sp-pillar-desc">
              Convert expected meal demand into suggested preparation quantities using a
              configurable safety buffer and plain-language factor explanations.
            </div>
          </div>
          <div>
            <div class="sp-pillar-num">03</div>
            <div class="sp-pillar-title">Separate assumptions from facts</div>
            <div class="sp-pillar-desc">
              Synthetic demonstration records are clearly labelled across every screen, and
              real hostel CSV observations can replace them without code changes.
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
