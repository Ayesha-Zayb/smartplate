"""Side-by-side what-if scenario comparison powered directly by the saved model pipeline."""

from __future__ import annotations

from datetime import date, timedelta

import plotly.graph_objects as go
import streamlit as st

from pages.ui_components import (
    apply_chart_theme,
    render_data_source_notice,
    render_kpi_card,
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
    WEEKDAYS,
)
from src.predict import artifacts_exist, load_metadata, predict_meal_demand


def _date_for_weekday(target_weekday: str) -> date:
    today = date.today() + timedelta(days=1)
    for offset in range(7):
        candidate = today + timedelta(days=offset)
        if candidate.strftime("%A") == target_weekday:
            return candidate
    return today


def render_scenario_lab() -> None:
    """Render side-by-side baseline vs modified scenario analysis."""
    render_page_header(
        title="Scenario Lab",
        subtitle="Modify attendance, menu category, weekday, or operational context and compare predictions side by side.",
        eyebrow="Sensitivity Testing",
    )

    if not artifacts_exist():
        st.warning("No trained models found. Run `python scripts/train_models.py` first.")
        return

    metadata = load_metadata()
    render_data_source_notice(
        is_synthetic=metadata.get("is_synthetic", True),
        data_source=metadata.get("data_source", "synthetic"),
    )

    model_options = ["Best Model"] + list(MODEL_FILENAMES.keys())
    top_l, top_r = st.columns([0.6, 0.4])
    with top_l:
        chosen_model = st.selectbox(
            "Model used for comparison",
            options=model_options,
            index=0,
            help=f"Best Model maps to {metadata['best_model_name']}.",
        )
    with top_r:
        safety_margin = st.slider(
            "Safety margin (%)",
            min_value=0.0,
            max_value=20.0,
            value=float(st.session_state.get("safety_margin_pct", DEFAULT_SAFETY_MARGIN_PCT)),
            step=0.5,
            key="sl_margin",
        )

    col_base, col_scen = st.columns(2, gap="large")

    with col_base:
        with st.container(border=True):
            st.markdown('<div class="sp-section-heading" style="margin-top:0;">Baseline configuration</div>', unsafe_allow_html=True)
            b_day = st.selectbox("Weekday", WEEKDAYS, index=2, key="sl_b_day")
            b_meal = st.selectbox("Meal type", MEAL_TYPES, index=2, key="sl_b_meal")
            b_cat = st.selectbox("Meal category", MEAL_CATEGORIES, index=1, key="sl_b_cat")
            b_pop = st.selectbox("Popularity tier", POPULARITY_TIERS, index=1, key="sl_b_pop")
            b_att = st.number_input("Expected attendance", min_value=20, max_value=2000, value=240, step=10, key="sl_b_att")
            b_weather = st.selectbox("Weather", WEATHER_CONDITIONS, index=0, key="sl_b_weather")
            b_exam = st.checkbox("Exam period", value=False, key="sl_b_exam")
            b_event = st.checkbox("Special event", value=False, key="sl_b_event")

    with col_scen:
        with st.container(border=True):
            st.markdown('<div class="sp-section-heading" style="margin-top:0;">Scenario configuration</div>', unsafe_allow_html=True)
            s_day = st.selectbox("Weekday ", WEEKDAYS, index=4, key="sl_s_day")
            s_meal = st.selectbox("Meal type ", MEAL_TYPES, index=1, key="sl_s_meal")
            s_cat = st.selectbox("Meal category ", MEAL_CATEGORIES, index=3, key="sl_s_cat")
            s_pop = st.selectbox("Popularity tier ", POPULARITY_TIERS, index=2, key="sl_s_pop")
            s_att = st.number_input("Expected attendance ", min_value=20, max_value=2000, value=260, step=10, key="sl_s_att")
            s_weather = st.selectbox("Weather ", WEATHER_CONDITIONS, index=2, key="sl_s_weather")
            s_exam = st.checkbox("Exam period ", value=False, key="sl_s_exam")
            s_event = st.checkbox("Special event ", value=False, key="sl_s_event")

    base_payload = {
        "date": _date_for_weekday(b_day).isoformat(),
        "day_of_week": b_day,
        "meal_type": b_meal,
        "menu_items": f"{b_cat} hostel meal",
        "meal_category": b_cat,
        "popularity_tier": b_pop,
        "expected_attendance": b_att,
        "weather_condition": b_weather,
        "temperature_c": 24.0,
        "is_exam_period": b_exam,
        "special_event": b_event,
    }
    scen_payload = {
        "date": _date_for_weekday(s_day).isoformat(),
        "day_of_week": s_day,
        "meal_type": s_meal,
        "menu_items": f"{s_cat} hostel meal",
        "meal_category": s_cat,
        "popularity_tier": s_pop,
        "expected_attendance": s_att,
        "weather_condition": s_weather,
        "temperature_c": 24.0,
        "is_exam_period": s_exam,
        "special_event": s_event,
    }

    try:
        base_res = predict_meal_demand(base_payload, model_name=chosen_model, safety_margin_pct=safety_margin)
        scen_res = predict_meal_demand(scen_payload, model_name=chosen_model, safety_margin_pct=safety_margin)
    except Exception as exc:
        st.error(f"Scenario comparison failed: {exc}")
        return

    delta_demand = scen_res["predicted_portions"] - base_res["predicted_portions"]
    delta_pct = (
        (delta_demand / base_res["predicted_portions"]) * 100.0
        if base_res["predicted_portions"] > 0
        else 0.0
    )
    delta_prep = scen_res["suggested_preparation"] - base_res["suggested_preparation"]

    st.markdown("<div style='height: 1.0rem;'></div>", unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            label="Baseline demand",
            value=f"{base_res['predicted_portions']}",
            note=f"Suggested prep: {base_res['suggested_preparation']}",
        )
    with k2:
        render_kpi_card(
            label="Scenario demand",
            value=f"{scen_res['predicted_portions']}",
            note=f"Suggested prep: {scen_res['suggested_preparation']}",
            tone="forest",
        )
    with k3:
        sign = "+" if delta_demand >= 0 else ""
        render_kpi_card(
            label="Demand change",
            value=f"{sign}{delta_demand}",
            note=f"{sign}{delta_pct:.1f}% vs baseline",
            tone="terracotta" if delta_demand > 0 else "default",
        )
    with k4:
        p_sign = "+" if delta_prep >= 0 else ""
        render_kpi_card(
            label="Preparation delta",
            value=f"{p_sign}{delta_prep}",
            note=f"Model: {base_res['model_name']}",
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    ch_l, ch_r = st.columns([0.95, 1.05], gap="large")
    with ch_l:
        fig_bar = go.Figure()
        fig_bar.add_trace(
            go.Bar(
                name="Baseline",
                x=["Predicted Demand", "Suggested Prep"],
                y=[base_res["predicted_portions"], base_res["suggested_preparation"]],
                marker_color=PALETTE["sage"],
                text=[base_res["predicted_portions"], base_res["suggested_preparation"]],
                textposition="outside",
            )
        )
        fig_bar.add_trace(
            go.Bar(
                name="Scenario",
                x=["Predicted Demand", "Suggested Prep"],
                y=[scen_res["predicted_portions"], scen_res["suggested_preparation"]],
                marker_color=PALETTE["forest"],
                text=[scen_res["predicted_portions"], scen_res["suggested_preparation"]],
                textposition="outside",
            )
        )
        fig_bar.update_layout(barmode="group", bargap=0.35)
        fig_bar.update_yaxes(title_text="Portions", rangemode="tozero")
        apply_chart_theme(fig_bar, title="Baseline vs Scenario", height=305)
        st.plotly_chart(fig_bar, width="stretch", config={"displayModeBar": False})

    with ch_r:
        # Real attendance sensitivity sweep around baseline attendance
        levels = sorted({max(30, int(round(b_att * factor))) for factor in [0.7, 0.8, 0.9, 1.0, 1.1, 1.2]})
        base_curve = []
        scen_curve = []
        for att in levels:
            bp = dict(base_payload, expected_attendance=att)
            sp = dict(scen_payload, expected_attendance=att)
            base_curve.append(predict_meal_demand(bp, model_name=chosen_model)["predicted_demand"])
            scen_curve.append(predict_meal_demand(sp, model_name=chosen_model)["predicted_demand"])

        fig_curve = go.Figure()
        fig_curve.add_trace(
            go.Scatter(
                x=levels,
                y=base_curve,
                name="Baseline config",
                mode="lines+markers",
                line=dict(color=PALETTE["sage"], width=2),
            )
        )
        fig_curve.add_trace(
            go.Scatter(
                x=levels,
                y=scen_curve,
                name="Scenario config",
                mode="lines+markers",
                line=dict(color=PALETTE["forest"], width=2.2),
            )
        )
        fig_curve.update_xaxes(title_text="Expected attendance (students)")
        fig_curve.update_yaxes(title_text="Predicted portions")
        apply_chart_theme(fig_curve, title="Attendance Sensitivity Curve", height=305)
        st.plotly_chart(fig_curve, width="stretch", config={"displayModeBar": False})
