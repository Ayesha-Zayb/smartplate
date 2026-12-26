"""Transparent food preparation efficiency and estimated surplus/shortage analysis."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from pages.ui_components import (
    apply_chart_theme,
    render_data_source_notice,
    render_kpi_card,
    render_page_header,
)
from src.config import DEFAULT_SAFETY_MARGIN_PCT, PALETTE
from src.metrics import compute_waste_comparison
from src.predict import load_evaluation_predictions, load_metadata


def render_waste_insights() -> None:
    """Render surplus, shortage, and preparation efficiency analysis using transparent formulas."""
    render_page_header(
        title="Waste Insights",
        subtitle="Evaluate the trade-off between over-preparation surplus and shortage risk on the holdout period.",
        eyebrow="Food Management Metrics",
    )

    eval_df = load_evaluation_predictions()
    metadata = load_metadata()

    if eval_df is None or eval_df.empty or metadata is None:
        st.warning("Holdout evaluation records are unavailable. Run `python scripts/train_models.py` first.")
        return

    render_data_source_notice(
        is_synthetic=metadata.get("is_synthetic", True),
        data_source=metadata.get("data_source", "synthetic"),
    )

    safety_margin = st.slider(
        "Model preparation safety margin (%)",
        min_value=0.0,
        max_value=20.0,
        value=float(st.session_state.get("safety_margin_pct", DEFAULT_SAFETY_MARGIN_PCT)),
        step=0.5,
        help="Increasing the safety margin lowers shortage risk while raising estimated surplus.",
    )
    st.session_state["safety_margin_pct"] = safety_margin

    summary = compute_waste_comparison(
        eval_df,
        predicted_col="best_model_prediction",
        safety_margin_pct=safety_margin,
    )

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            label="Estimated surplus",
            value=f"{summary['total_model_surplus']:,}",
            note=f"Avg {summary['avg_model_surplus_per_meal']:.1f} portions / meal",
            tone="terracotta",
        )
    with k2:
        render_kpi_card(
            label="Estimated shortage",
            value=f"{summary['total_model_shortage']:,}",
            note=f"Avg {summary['avg_model_shortage_per_meal']:.1f} portions / meal",
        )
    with k3:
        render_kpi_card(
            label="Preparation efficiency",
            value=f"{summary['model_efficiency_pct']:.1f}%",
            note=f"Suggested total: {summary['total_suggested_preparation']:,} portions",
            tone="forest",
        )
    with k4:
        if summary.get("has_baseline"):
            render_kpi_card(
                label="Potential surplus reduction",
                value=f"{summary['potential_surplus_reduction_pct']:.1f}%",
                note=f"{summary['potential_surplus_reduction']:,} fewer surplus portions vs baseline",
                tone="forest",
            )
        else:
            render_kpi_card(
                label="Meals evaluated",
                value=f"{summary['meal_count']}",
                note="No baseline prepared_quantity column provided",
            )

    st.markdown("<div style='height: 1.0rem;'></div>", unsafe_allow_html=True)

    rows_df = summary["rows"]

    col_l, col_r = st.columns([1.15, 0.85], gap="large")

    with col_l:
        if summary.get("has_baseline"):
            fig_cmp = go.Figure()
            fig_cmp.add_trace(
                go.Bar(
                    name="Baseline preparation rule",
                    x=["Estimated Surplus", "Estimated Shortage"],
                    y=[summary["total_baseline_surplus"], summary["total_baseline_shortage"]],
                    marker_color=PALETTE["terracotta"],
                    text=[summary["total_baseline_surplus"], summary["total_baseline_shortage"]],
                    textposition="outside",
                )
            )
            fig_cmp.add_trace(
                go.Bar(
                    name=f"Model + {safety_margin:.1f}% margin",
                    x=["Estimated Surplus", "Estimated Shortage"],
                    y=[summary["total_model_surplus"], summary["total_model_shortage"]],
                    marker_color=PALETTE["forest"],
                    text=[summary["total_model_surplus"], summary["total_model_shortage"]],
                    textposition="outside",
                )
            )
            fig_cmp.update_layout(barmode="group", bargap=0.35)
            fig_cmp.update_yaxes(title_text="Total portions (holdout)", rangemode="tozero")
            apply_chart_theme(fig_cmp, title="Baseline vs Model-Informed Outcomes", height=320)
            st.plotly_chart(fig_cmp, width="stretch", config={"displayModeBar": False})
        else:
            fig_single = go.Figure(
                data=[
                    go.Bar(
                        x=["Estimated Surplus", "Estimated Shortage"],
                        y=[summary["total_model_surplus"], summary["total_model_shortage"]],
                        marker_color=[PALETTE["terracotta"], PALETTE["sage"]],
                        text=[summary["total_model_surplus"], summary["total_model_shortage"]],
                        textposition="outside",
                    )
                ]
            )
            fig_single.update_yaxes(title_text="Total portions (holdout)", rangemode="tozero")
            apply_chart_theme(fig_single, title="Holdout Surplus vs Shortage", height=320)
            st.plotly_chart(fig_single, width="stretch", config={"displayModeBar": False})

    with col_r:
        by_meal = rows_df.groupby("meal_type", as_index=False)[["model_surplus", "model_shortage"]].mean()
        fig_meal = go.Figure()
        fig_meal.add_trace(
            go.Bar(
                name="Avg. surplus",
                x=by_meal["meal_type"],
                y=by_meal["model_surplus"].round(1),
                marker_color=PALETTE["sage"],
            )
        )
        fig_meal.add_trace(
            go.Bar(
                name="Avg. shortage",
                x=by_meal["meal_type"],
                y=by_meal["model_shortage"].round(1),
                marker_color=PALETTE["terracotta"],
            )
        )
        fig_meal.update_layout(barmode="group")
        fig_meal.update_yaxes(title_text="Portions per meal", rangemode="tozero")
        apply_chart_theme(fig_meal, title="Average Error by Meal Type", height=320)
        st.plotly_chart(fig_meal, width="stretch", config={"displayModeBar": False})

    st.markdown('<div class="sp-section-heading">Transparent calculation formulas</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="sp-card">
          <div class="sp-formula-box">Suggested Preparation = ceil(Predicted Demand * (1 + Safety Margin / 100))</div>
          <div class="sp-formula-box">Estimated Surplus     = max(Prepared Quantity - Actual Demand, 0)</div>
          <div class="sp-formula-box">Estimated Shortage    = max(Actual Demand - Prepared Quantity, 0)</div>
          <div class="sp-formula-box">Preparation Efficiency (%) = (sum(min(Actual Demand, Prepared Quantity)) / sum(Prepared Quantity)) * 100</div>
          <p style="font-size:0.84rem; color:#777A70; margin:0.75rem 0 0 0; line-height:1.55;">
            <strong>Important distinction:</strong> Estimated surplus represents portions prepared above
            forecasted/observed demand, not physically weighed kitchen leftovers or plate waste.
            SmartPlate intentionally avoids reporting financial cost savings or environmental impact
            figures until real food weight logs, ingredient unit costs, and disposal measurements are supplied.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
