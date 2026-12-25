"""Overview dashboard summarizing live model forecasts, holdout metrics, and next-day plan."""

from __future__ import annotations

from datetime import date, timedelta

import plotly.graph_objects as go
import streamlit as st

from pages.ui_components import (
    apply_chart_theme,
    render_data_source_notice,
    render_editorial_note,
    render_kpi_card,
    render_page_header,
)
from src.config import DEFAULT_SAFETY_MARGIN_PCT, MEAL_TYPES, PALETTE
from src.data_loader import infer_default_context, load_active_dataset, load_hostel_menu
from src.metrics import compute_waste_comparison
from src.predict import (
    artifacts_exist,
    load_evaluation_predictions,
    load_metadata,
    predict_meal_demand,
)
from src.recommendations import build_overview_recommendation


def render_overview() -> None:
    """Render the main Overview dashboard powered strictly by trained models."""
    render_page_header(
        title="Overview",
        subtitle="Tomorrow's meal forecast, preparation guidance, and holdout model summary.",
        eyebrow="Planning Summary",
    )

    if not artifacts_exist():
        st.warning(
            "Trained models are not available yet. Run `python scripts/train_models.py` "
            "from the project root, or upload a dataset in Data Explorer to train."
        )
        return

    metadata = load_metadata()
    eval_df = load_evaluation_predictions()
    active_df, is_synthetic = load_active_dataset()
    menu_df = load_hostel_menu()
    defaults = infer_default_context(active_df)

    render_data_source_notice(
        is_synthetic=metadata.get("is_synthetic", is_synthetic),
        data_source=metadata.get("data_source", "synthetic"),
    )

    safety_margin = st.session_state.get("safety_margin_pct", DEFAULT_SAFETY_MARGIN_PCT)

    # Forecast tomorrow using the menu template and active model
    last_data_date = active_df["date"].max().date() if not active_df.empty else date.today()
    forecast_date = max(date.today() + timedelta(days=1), last_data_date + timedelta(days=1))
    # Keep tomorrow's displayed date practical relative to the active data window
    if (date.today() - last_data_date).days <= 7:
        forecast_date = date.today() + timedelta(days=1)

    forecast_weekday = forecast_date.strftime("%A")
    is_weekend = forecast_date.weekday() >= 5
    default_attendance = defaults["expected_attendance"]
    if is_weekend:
        default_attendance = max(50, int(round(default_attendance * 0.78)))

    tomorrow_rows = []
    tomorrow_preds = {}
    for meal_type in MEAL_TYPES:
        match = menu_df[
            (menu_df["day_of_week"] == forecast_weekday) & (menu_df["meal_type"] == meal_type)
        ]
        if not match.empty:
            row = match.iloc[0]
            menu_items = str(row["menu_items"])
            category = str(row["meal_category"])
            popularity = str(row["popularity_tier"])
        else:
            menu_items = "Standard Hostel Meal"
            category = "Standard"
            popularity = "Medium"

        payload = {
            "date": forecast_date.isoformat(),
            "day_of_week": forecast_weekday,
            "meal_type": meal_type,
            "menu_items": menu_items,
            "meal_category": category,
            "popularity_tier": popularity,
            "expected_attendance": default_attendance,
            "weather_condition": defaults["weather_condition"],
            "temperature_c": defaults["temperature_c"],
            "is_exam_period": False,
            "special_event": False,
        }
        pred = predict_meal_demand(payload, safety_margin_pct=safety_margin)
        tomorrow_preds[meal_type] = pred
        tomorrow_rows.append(
            {
                "Meal": meal_type,
                "Menu": menu_items,
                "Category": category,
                "Predicted Demand": pred["predicted_portions"],
                "Suggested Prep": pred["suggested_preparation"],
                "Safety Buffer": pred["buffer_portions"],
            }
        )

    total_predicted = sum(r["Predicted Demand"] for r in tomorrow_rows)
    total_suggested = sum(r["Suggested Prep"] for r in tomorrow_rows)

    best_name = metadata["best_model_name"]
    best_metrics = metadata["models"][best_name]["metrics"]

    waste_summary = (
        compute_waste_comparison(eval_df, "best_model_prediction", safety_margin_pct=safety_margin)
        if eval_df is not None
        else {"has_baseline": False}
    )

    test_range = metadata.get("test_date_range", {})
    period_label = f"{forecast_date.strftime('%a, %d %b %Y')} ({forecast_weekday})"

    # Top metadata strip
    strip_l, strip_r = st.columns([0.68, 0.32])
    with strip_l:
        st.markdown(
            f"""
            <div style="font-size:0.88rem; color:#777A70; margin-bottom:0.8rem;">
              Next forecasting day: <strong style="color:#292D29;">{period_label}</strong>
              &nbsp;&middot;&nbsp; Expected attendance baseline: <strong style="color:#292D29;">{default_attendance} students</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with strip_r:
        new_margin = st.slider(
            "Safety margin (%)",
            min_value=0.0,
            max_value=20.0,
            value=float(safety_margin),
            step=1.0,
            key="overview_safety_slider",
            help="Buffer applied above predicted demand to reduce shortage risk.",
        )
        if new_margin != safety_margin:
            st.session_state["safety_margin_pct"] = new_margin
            st.rerun()

    # Four quiet KPI cards
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            label="Predicted daily demand",
            value=f"{total_predicted}",
            note=f"Total portions across 3 meals ({forecast_weekday})",
            tone="forest",
        )
    with k2:
        render_kpi_card(
            label="Suggested preparation",
            value=f"{total_suggested}",
            note=f"Includes {safety_margin:.0f}% safety buffer (+{total_suggested - total_predicted})",
        )
    with k3:
        avg_surplus = waste_summary.get("avg_model_surplus_per_meal", 0.0)
        avg_shortage = waste_summary.get("avg_model_shortage_per_meal", 0.0)
        render_kpi_card(
            label="Holdout surplus / shortage",
            value=f"{avg_surplus:.1f} / {avg_shortage:.1f}",
            note="Avg. estimated portions per meal (test split)",
            tone="terracotta",
        )
    with k4:
        render_kpi_card(
            label="Selected model RMSE",
            value=f"{best_metrics['rmse']:.2f}",
            note=f"{best_name} | MAE {best_metrics['mae']:.2f} | R2 {best_metrics['r2']:.3f}",
        )

    st.markdown("<div style='height: 1.15rem;'></div>", unsafe_allow_html=True)

    # Recommendation banner grounded in actual model outputs
    focus_pred = tomorrow_preds.get("Dinner") or tomorrow_preds.get("Lunch")
    rec_text = build_overview_recommendation(focus_pred, waste_summary)
    render_editorial_note("Operational recommendation", rec_text)

    st.markdown("<div style='height: 1.1rem;'></div>", unsafe_allow_html=True)

    # Main content split: tomorrow's chart + schedule table
    left_col, right_col = st.columns([1.08, 1.0], gap="large")

    with left_col:
        fig = go.Figure()
        meals = [r["Meal"] for r in tomorrow_rows]
        fig.add_trace(
            go.Bar(
                name="Predicted demand",
                x=meals,
                y=[r["Predicted Demand"] for r in tomorrow_rows],
                marker_color=PALETTE["sage"],
                text=[r["Predicted Demand"] for r in tomorrow_rows],
                textposition="outside",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Suggested preparation",
                x=meals,
                y=[r["Suggested Prep"] for r in tomorrow_rows],
                marker_color=PALETTE["forest"],
                text=[r["Suggested Prep"] for r in tomorrow_rows],
                textposition="outside",
            )
        )
        fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.12)
        fig.update_yaxes(title_text="Portions", rangemode="tozero")
        apply_chart_theme(fig, title=f"Tomorrow's Forecast ({forecast_weekday})", height=320)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    with right_col:
        st.markdown('<div class="sp-section-heading" style="margin-top:0.2rem;">Tomorrow\'s meal schedule</div>', unsafe_allow_html=True)
        st.markdown(
            "<p style='font-size:0.84rem; color:#777A70; margin-bottom:0.75rem;'>"
            "Menu entries come from the hostel menu template; predictions come live from the saved pipeline.</p>",
            unsafe_allow_html=True,
        )
        import pandas as pd
        st.dataframe(
            pd.DataFrame(tomorrow_rows),
            width="stretch",
            hide_index=True,
        )

        st.markdown(
            f"""
            <div style="font-size:0.8rem; color:#777A70; margin-top:0.65rem; line-height:1.5;">
              Holdout evaluation period: {test_range.get('start', 'N/A')} to {test_range.get('end', 'N/A')}
              ({metadata.get('test_records', 0)} meal services, chronological split).
            </div>
            """,
            unsafe_allow_html=True,
        )
