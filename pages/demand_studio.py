"""Interactive single-meal prediction workspace backed by saved scikit-learn pipelines."""

from __future__ import annotations

from datetime import date, timedelta

import plotly.graph_objects as go
import streamlit as st

from pages.ui_components import (
    apply_chart_theme,
    render_data_source_notice,
    render_editorial_note,
    render_page_header,
)
from src.config import (
    DEFAULT_SAFETY_MARGIN_PCT,
    MEAL_CATEGORIES,
    MEAL_TYPES,
    MODEL_FILENAMES,
    PALETTE,
    POPULARITY_TIERS,
    WEATHER_CONDITIONS,
)
from src.data_loader import infer_default_context, load_active_dataset, load_hostel_menu
from src.predict import (
    artifacts_exist,
    load_metadata,
    predict_all_models,
    predict_meal_demand,
)
from src.recommendations import build_meal_recommendation


def _lookup_menu_defaults(menu_df, weekday: str, meal_type: str) -> tuple[str, str, str]:
    match = menu_df[(menu_df["day_of_week"] == weekday) & (menu_df["meal_type"] == meal_type)]
    if not match.empty:
        row = match.iloc[0]
        return str(row["menu_items"]), str(row["meal_category"]), str(row["popularity_tier"])
    return "Standard Meal", "Standard", "Medium"


def render_demand_studio() -> None:
    """Render the Demand Studio interactive prediction workspace."""
    render_page_header(
        title="Demand Studio",
        subtitle="Configure an upcoming meal service and generate live portion forecasts from trained models.",
        eyebrow="Interactive Prediction",
    )

    if not artifacts_exist():
        st.warning("No trained models found. Run `python scripts/train_models.py` first.")
        return

    metadata = load_metadata()
    active_df, is_synthetic = load_active_dataset()
    menu_df = load_hostel_menu()
    defaults = infer_default_context(active_df)

    render_data_source_notice(
        is_synthetic=metadata.get("is_synthetic", is_synthetic),
        data_source=metadata.get("data_source", "synthetic"),
    )

    default_date = date.today() + timedelta(days=1)
    if "ds_date" not in st.session_state:
        st.session_state["ds_date"] = default_date
    if "ds_meal_type" not in st.session_state:
        st.session_state["ds_meal_type"] = "Dinner"

    left_col, right_col = st.columns([1.05, 1.0], gap="large")

    with left_col:
        st.markdown('<div class="sp-section-heading" style="margin-top:0;">Meal parameters</div>', unsafe_allow_html=True)

        # Quick menu prefill controls outside form so changing date/meal can load menu items
        c_date, c_meal = st.columns(2)
        with c_date:
            selected_date = st.date_input(
                "Meal date",
                value=st.session_state["ds_date"],
                key="ds_date_input",
            )
            st.session_state["ds_date"] = selected_date
        with c_meal:
            meal_type = st.selectbox(
                "Meal type",
                options=MEAL_TYPES,
                index=MEAL_TYPES.index(st.session_state["ds_meal_type"]),
                key="ds_meal_input",
            )
            st.session_state["ds_meal_type"] = meal_type

        weekday = selected_date.strftime("%A")
        is_weekend_auto = selected_date.weekday() >= 5
        st.caption(
            f"Derived weekday: {weekday} ({'Weekend' if is_weekend_auto else 'Weekday'})"
        )

        auto_items, auto_category, auto_popularity = _lookup_menu_defaults(
            menu_df, weekday, meal_type
        )

        # Reset menu text field whenever day/meal combination changes
        combo_key = f"{weekday}_{meal_type}"
        if st.session_state.get("ds_last_combo") != combo_key:
            st.session_state["ds_menu_items"] = auto_items
            st.session_state["ds_category"] = (
                auto_category if auto_category in MEAL_CATEGORIES else "Standard"
            )
            st.session_state["ds_popularity"] = (
                auto_popularity if auto_popularity in POPULARITY_TIERS else "Medium"
            )
            st.session_state["ds_last_combo"] = combo_key

        with st.form("demand_prediction_form", clear_on_submit=False):
            menu_items = st.text_input(
                "Menu items",
                value=st.session_state.get("ds_menu_items", auto_items),
                help="Pre-filled from the weekly hostel menu template. You may edit freely.",
            )

            c_cat, c_pop = st.columns(2)
            with c_cat:
                cat_default = st.session_state.get("ds_category", "Standard")
                meal_category = st.selectbox(
                    "Meal category",
                    options=MEAL_CATEGORIES,
                    index=MEAL_CATEGORIES.index(cat_default) if cat_default in MEAL_CATEGORIES else 1,
                )
            with c_pop:
                pop_default = st.session_state.get("ds_popularity", "Medium")
                popularity_tier = st.selectbox(
                    "Menu popularity tier",
                    options=POPULARITY_TIERS,
                    index=POPULARITY_TIERS.index(pop_default) if pop_default in POPULARITY_TIERS else 1,
                )

            c_att, c_temp = st.columns(2)
            with c_att:
                default_att = defaults["expected_attendance"]
                if is_weekend_auto:
                    default_att = max(50, int(round(default_att * 0.78)))
                expected_attendance = st.number_input(
                    "Expected student attendance",
                    min_value=1,
                    max_value=5000,
                    value=int(default_att),
                    step=5,
                )
            with c_temp:
                temperature_c = st.number_input(
                    "Ambient temperature (C)",
                    min_value=-15.0,
                    max_value=55.0,
                    value=float(defaults["temperature_c"]),
                    step=0.5,
                )

            c_weather, c_model = st.columns(2)
            with c_weather:
                weather_condition = st.selectbox(
                    "Weather condition",
                    options=WEATHER_CONDITIONS,
                    index=0,
                )
            with c_model:
                model_options = ["Best Model"] + list(MODEL_FILENAMES.keys())
                selected_model = st.selectbox(
                    "Forecasting model",
                    options=model_options,
                    index=0,
                    help=f"Best Model currently maps to {metadata['best_model_name']}.",
                )

            safety_margin = st.slider(
                "Safety margin (%)",
                min_value=0.0,
                max_value=25.0,
                value=float(st.session_state.get("safety_margin_pct", DEFAULT_SAFETY_MARGIN_PCT)),
                step=0.5,
            )

            f1, f2 = st.columns(2)
            with f1:
                is_exam_period = st.checkbox("Exam period active", value=False)
            with f2:
                special_event = st.checkbox("Special campus event", value=False)

            b1, b2 = st.columns([0.68, 0.32])
            with b1:
                submitted = st.form_submit_button("Predict Demand", width="stretch")
            with b2:
                reset_clicked = st.form_submit_button("Reset", width="stretch")

        if reset_clicked:
            st.session_state.pop("ds_last_result", None)
            st.session_state.pop("ds_all_models", None)
            st.session_state.pop("ds_last_combo", None)
            st.session_state["ds_date"] = default_date
            st.session_state["ds_meal_type"] = "Dinner"
            st.rerun()

        if submitted:
            payload = {
                "date": selected_date.isoformat(),
                "day_of_week": weekday,
                "meal_type": meal_type,
                "menu_items": menu_items,
                "meal_category": meal_category,
                "popularity_tier": popularity_tier,
                "expected_attendance": expected_attendance,
                "weather_condition": weather_condition,
                "temperature_c": temperature_c,
                "is_exam_period": is_exam_period,
                "special_event": special_event,
            }
            try:
                result = predict_meal_demand(
                    payload,
                    model_name=selected_model,
                    safety_margin_pct=safety_margin,
                )
                all_models_df = predict_all_models(payload, safety_margin_pct=safety_margin)
                st.session_state["safety_margin_pct"] = safety_margin
                st.session_state["ds_last_result"] = result
                st.session_state["ds_all_models"] = all_models_df
            except ValueError as exc:
                st.error(f"Input validation error: {exc}")
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

    with right_col:
        st.markdown('<div class="sp-section-heading" style="margin-top:0;">Forecast output</div>', unsafe_allow_html=True)

        result = st.session_state.get("ds_last_result")
        if result is None:
            st.markdown(
                """
                <div class="sp-card" style="padding:2rem 1.5rem; color:#777A70;">
                  <div style="font-family:'Playfair Display',Georgia,serif; font-size:1.25rem; color:#292D29; margin-bottom:0.45rem;">
                    Ready to generate a forecast
                  </div>
                  <p style="font-size:0.9rem; line-height:1.58; margin:0;">
                    Adjust the meal parameters on the left and click <strong>Predict Demand</strong>.
                    Inputs are validated, transformed through the saved preprocessing pipeline,
                    and passed directly to the selected scikit-learn model.
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        st.markdown(
            f"""
            <div class="sp-prediction-hero">
              <div class="sp-eyebrow" style="margin-bottom:0.25rem;">
                {result['normalized_input']['day_of_week']} &middot; {result['normalized_input']['meal_type']} &middot; {result['model_name']}
              </div>
              <div class="sp-kpi-label" style="margin-top:0.4rem;">Predicted meal demand</div>
              <div class="sp-prediction-number">{result['predicted_portions']} <span style="font-size:1.1rem; font-family:'Inter',sans-serif; color:#777A70; font-weight:400;">portions</span></div>
              <div class="sp-prediction-meta-grid">
                <div>
                  <div class="sp-meta-label">Suggested preparation</div>
                  <div class="sp-meta-value" style="color:#244C3A;">{result['suggested_preparation']} portions</div>
                </div>
                <div>
                  <div class="sp-meta-label">Safety buffer ({result['safety_margin_pct']:.1f}%)</div>
                  <div class="sp-meta-value">+{result['buffer_portions']} portions</div>
                </div>
                <div>
                  <div class="sp-meta-label">Attendance turnout ratio</div>
                  <div class="sp-meta-value">{result['attendance_capture_pct']:.1f}%</div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

        rec = build_meal_recommendation(result)
        render_editorial_note("Why this recommendation", rec["summary"])

        st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown("<div style='font-size:0.84rem; font-weight:600; color:#292D29; margin-bottom:0.35rem;'>Contributing factors</div>", unsafe_allow_html=True)
            for factor in rec["factors"]:
                st.markdown(f"- {factor}")
            if rec.get("uncertainty_note"):
                st.caption(rec["uncertainty_note"])

        all_df = st.session_state.get("ds_all_models")
        if all_df is not None and not all_df.empty:
            st.markdown("<div style='height: 0.8rem;'></div>", unsafe_allow_html=True)
            fig = go.Figure(
                data=[
                    go.Bar(
                        x=all_df["Model"],
                        y=all_df["Predicted Demand"],
                        marker_color=[
                            PALETTE["forest"] if s == "Yes" else PALETTE["sage"]
                            for s in all_df["Selected Best"]
                        ],
                        text=all_df["Predicted Demand"],
                        textposition="outside",
                    )
                ]
            )
            fig.update_yaxes(title_text="Portions", rangemode="tozero")
            apply_chart_theme(fig, title="Cross-Model Forecast Check", height=250)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
