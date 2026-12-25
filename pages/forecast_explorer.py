"""Interactive historical and holdout forecast visualizations."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pages.ui_components import (
    apply_chart_theme,
    render_data_source_notice,
    render_page_header,
)
from src.config import MEAL_TYPES, PALETTE, WEEKDAYS
from src.data_loader import load_active_dataset
from src.predict import load_evaluation_predictions, load_metadata


def _pred_col_for_model(model_name: str) -> str:
    return f"pred_{model_name.lower().replace(' ', '_')}"


def render_forecast_explorer() -> None:
    """Render time trends, meal/weekday patterns, and holdout predicted-vs-actual charts."""
    render_page_header(
        title="Forecast Explorer",
        subtitle="Inspect historical demand patterns alongside out-of-sample model predictions.",
        eyebrow="Trends and Patterns",
    )

    try:
        df, is_synthetic = load_active_dataset()
    except FileNotFoundError as exc:
        st.warning(str(exc))
        return

    metadata = load_metadata() or {}
    eval_df = load_evaluation_predictions()

    render_data_source_notice(
        is_synthetic=metadata.get("is_synthetic", is_synthetic),
        data_source=metadata.get("data_source", "synthetic"),
    )

    # Filter bar
    min_date = df["date"].min().date()
    max_date = df["date"].max().date()

    f1, f2, f3 = st.columns([1.2, 1.0, 0.9], gap="medium")
    with f1:
        date_range = st.date_input(
            "Date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            key="fe_date_range",
        )
    with f2:
        selected_meals = st.multiselect(
            "Meal types",
            options=MEAL_TYPES,
            default=MEAL_TYPES,
            key="fe_meals",
        )
    with f3:
        model_names = list(metadata.get("models", {}).keys()) or ["Linear Regression"]
        best_idx = (
            model_names.index(metadata["best_model_name"])
            if metadata.get("best_model_name") in model_names
            else 0
        )
        chosen_model = st.selectbox(
            "Holdout comparison model",
            options=model_names,
            index=best_idx,
            key="fe_model",
        )

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    else:
        start_d, end_d = pd.to_datetime(min_date), pd.to_datetime(max_date)

    if not selected_meals:
        st.info("Select at least one meal type to display visualizations.")
        return

    filtered = df[
        (df["date"] >= start_d)
        & (df["date"] <= end_d)
        & (df["meal_type"].isin(selected_meals))
    ].copy()

    if filtered.empty:
        st.info("No records match the selected date range and meal filters.")
        return

    # Predicted vs actual (holdout test split only — never fabricated)
    if eval_df is not None and not eval_df.empty:
        pred_col = _pred_col_for_model(chosen_model)
        if pred_col not in eval_df.columns:
            pred_col = "best_model_prediction"

        ev = eval_df[
            (eval_df["date"] >= start_d)
            & (eval_df["date"] <= end_d)
            & (eval_df["meal_type"].isin(selected_meals))
        ].copy()

        if not ev.empty:
            daily_ev = (
                ev.groupby("date", as_index=False)[["actual_demand", pred_col]]
                .sum()
                .sort_values("date")
            )
            fig_pva = go.Figure()
            fig_pva.add_trace(
                go.Scatter(
                    x=daily_ev["date"],
                    y=daily_ev["actual_demand"],
                    name="Observed demand (holdout)",
                    mode="lines+markers",
                    line=dict(color=PALETTE["text"], width=2),
                    marker=dict(size=5),
                )
            )
            fig_pva.add_trace(
                go.Scatter(
                    x=daily_ev["date"],
                    y=daily_ev[pred_col],
                    name=f"Predicted ({chosen_model})",
                    mode="lines+markers",
                    line=dict(color=PALETTE["forest"], width=2, dash="dash"),
                    marker=dict(size=5),
                )
            )
            fig_pva.update_yaxes(title_text="Daily total portions")
            apply_chart_theme(
                fig_pva,
                title=f"Predicted vs Observed Demand — Holdout Split ({chosen_model})",
                height=340,
            )
            st.plotly_chart(fig_pva, width="stretch", config={"displayModeBar": False})
            st.caption(
                "Actual demand values above originate exclusively from the chronological holdout test split. "
                "SmartPlate does not generate actual observations for future dates."
            )
        else:
            st.info(
                "The selected date range falls outside the holdout test window "
                f"({eval_df['date'].min().date()} to {eval_df['date'].max().date()}). "
                "Widen the date range to inspect predicted versus actual values."
            )

    st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)

    # Full demand trend over time with 7-day rolling mean
    daily_trend = (
        filtered.groupby("date", as_index=False)["actual_demand"].sum().sort_values("date")
    )
    daily_trend["rolling_7d"] = daily_trend["actual_demand"].rolling(7, min_periods=1).mean()

    fig_trend = go.Figure()
    fig_trend.add_trace(
        go.Scatter(
            x=daily_trend["date"],
            y=daily_trend["actual_demand"],
            name="Daily total",
            mode="lines",
            line=dict(color=PALETTE["sage"], width=1.6),
        )
    )
    fig_trend.add_trace(
        go.Scatter(
            x=daily_trend["date"],
            y=daily_trend["rolling_7d"],
            name="7-day moving average",
            mode="lines",
            line=dict(color=PALETTE["forest"], width=2.4),
        )
    )
    fig_trend.update_yaxes(title_text="Portions")
    apply_chart_theme(fig_trend, title="Demand Trend Over Time", height=315)
    st.plotly_chart(fig_trend, width="stretch", config={"displayModeBar": False})

    # Secondary breakdown: meal type & weekday
    col_l, col_r = st.columns(2, gap="large")

    with col_l:
        meal_stats = (
            filtered.groupby("meal_type", as_index=False)["actual_demand"]
            .mean()
            .sort_values("actual_demand", ascending=False)
        )
        fig_meal = px.bar(
            meal_stats,
            x="meal_type",
            y="actual_demand",
            color="meal_type",
            color_discrete_map={
                "Breakfast": PALETTE["sage"],
                "Lunch": PALETTE["forest_soft"],
                "Dinner": PALETTE["forest"],
            },
            labels={"meal_type": "Meal type", "actual_demand": "Mean portions"},
        )
        fig_meal.update_layout(showlegend=False)
        fig_meal.update_traces(texttemplate="%{y:.1f}", textposition="outside")
        fig_meal.update_yaxes(rangemode="tozero")
        apply_chart_theme(fig_meal, title="Average Demand by Meal Type", height=300)
        st.plotly_chart(fig_meal, width="stretch", config={"displayModeBar": False})

    with col_r:
        wd_stats = filtered.groupby("day_of_week", as_index=False)["actual_demand"].mean()
        wd_stats["order"] = wd_stats["day_of_week"].apply(
            lambda d: WEEKDAYS.index(d) if d in WEEKDAYS else 99
        )
        wd_stats = wd_stats.sort_values("order")
        fig_wd = px.bar(
            wd_stats,
            x="day_of_week",
            y="actual_demand",
            labels={"day_of_week": "Weekday", "actual_demand": "Mean portions"},
        )
        fig_wd.update_traces(marker_color=PALETTE["terracotta"], texttemplate="%{y:.0f}", textposition="outside")
        fig_wd.update_yaxes(rangemode="tozero")
        apply_chart_theme(fig_wd, title="Average Demand by Weekday", height=300)
        st.plotly_chart(fig_wd, width="stretch", config={"displayModeBar": False})

    # Historical error summary on holdout split
    if eval_df is not None and not eval_df.empty:
        ev_err = eval_df[eval_df["meal_type"].isin(selected_meals)].copy()
        pred_col = _pred_col_for_model(chosen_model)
        if pred_col not in ev_err.columns:
            pred_col = "best_model_prediction"
        ev_err["abs_error"] = (ev_err["actual_demand"] - ev_err[pred_col]).abs()
        err_by_meal = ev_err.groupby("meal_type", as_index=False)["abs_error"].mean()
        err_by_meal["abs_error"] = err_by_meal["abs_error"].round(2)

        with st.expander("Holdout error breakdown by meal type"):
            st.dataframe(
                err_by_meal.rename(columns={"meal_type": "Meal Type", "abs_error": "Mean Absolute Error (portions)"}),
                width="stretch",
                hide_index=True,
            )
