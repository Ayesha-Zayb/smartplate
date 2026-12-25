"""Model training summary, three-model comparison, residuals, and scientific caveats."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pages.ui_components import (
    apply_chart_theme,
    render_data_source_notice,
    render_kpi_card,
    render_page_header,
)
from src.config import PALETTE
from src.evaluation import build_comparison_table, extract_feature_importance
from src.predict import (
    artifacts_exist,
    load_evaluation_predictions,
    load_metadata,
    load_model_pipeline,
)


def _pred_col(model_name: str) -> str:
    return f"pred_{model_name.lower().replace(' ', '_')}"


def render_model_performance() -> None:
    """Display honest chronological evaluation across all three trained regression models."""
    render_page_header(
        title="Model Performance",
        subtitle="Chronological holdout comparison of Linear Regression, Decision Tree, and Random Forest pipelines.",
        eyebrow="Evaluation and Diagnostics",
    )

    if not artifacts_exist():
        st.warning("No trained models found. Run `python scripts/train_models.py` first.")
        return

    metadata = load_metadata()
    eval_df = load_evaluation_predictions()
    comp_df = build_comparison_table(metadata)
    best_name = metadata["best_model_name"]
    best_metrics = metadata["models"][best_name]["metrics"]

    render_data_source_notice(
        is_synthetic=metadata.get("is_synthetic", True),
        data_source=metadata.get("data_source", "synthetic"),
    )

    # Highlight metrics for selected model
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            label="Selected best model",
            value=best_name.replace(" Regressor", ""),
            note="Chosen by lowest holdout RMSE",
            tone="forest",
        )
    with k2:
        render_kpi_card(
            label="Test MAE",
            value=f"{best_metrics['mae']:.2f}",
            note="Mean absolute error (portions)",
        )
    with k3:
        render_kpi_card(
            label="Test RMSE",
            value=f"{best_metrics['rmse']:.2f}",
            note="Root mean squared error (portions)",
        )
    with k4:
        render_kpi_card(
            label="Test R2 score",
            value=f"{best_metrics['r2']:.4f}",
            note="Variance explained on holdout set",
        )

    st.markdown("<div style='height: 1.0rem;'></div>", unsafe_allow_html=True)

    # Table comparing train vs test metrics to check overfitting transparently
    detailed_rows = []
    for model_name, info in metadata.get("models", {}).items():
        tm = info.get("metrics", {})
        trm = info.get("train_metrics", {})
        detailed_rows.append(
            {
                "Model": model_name,
                "Train MAE": trm.get("mae"),
                "Test MAE": tm.get("mae"),
                "Train RMSE": trm.get("rmse"),
                "Test RMSE": tm.get("rmse"),
                "Test R2": tm.get("r2"),
                "Selected": "Yes" if model_name == best_name else "No",
            }
        )
    st.markdown('<div class="sp-section-heading" style="margin-top:0;">Three-model benchmark</div>', unsafe_allow_html=True)
    st.dataframe(
        pd.DataFrame(detailed_rows).sort_values("Test RMSE"),
        width="stretch",
        hide_index=True,
    )

    # Metric comparison chart
    c1, c2 = st.columns(2, gap="large")
    with c1:
        fig_err = go.Figure()
        fig_err.add_trace(
            go.Bar(
                name="MAE",
                x=comp_df["Model"],
                y=comp_df["MAE"],
                marker_color=PALETTE["sage"],
                text=comp_df["MAE"],
                textposition="outside",
            )
        )
        fig_err.add_trace(
            go.Bar(
                name="RMSE",
                x=comp_df["Model"],
                y=comp_df["RMSE"],
                marker_color=PALETTE["forest"],
                text=comp_df["RMSE"],
                textposition="outside",
            )
        )
        fig_err.update_layout(barmode="group")
        fig_err.update_yaxes(title_text="Portions (lower is better)", rangemode="tozero")
        apply_chart_theme(fig_err, title="Error Comparison (MAE & RMSE)", height=310)
        st.plotly_chart(fig_err, width="stretch", config={"displayModeBar": False})

    with c2:
        fig_r2 = go.Figure(
            data=[
                go.Bar(
                    x=comp_df["Model"],
                    y=comp_df["R2"],
                    marker_color=[
                        PALETTE["forest"] if s == "Yes" else PALETTE["terracotta"]
                        for s in comp_df["Selected"]
                    ],
                    text=comp_df["R2"].round(4),
                    textposition="outside",
                )
            ]
        )
        fig_r2.update_yaxes(title_text="R2 Score (higher is better)", range=[0, min(1.08, max(comp_df["R2"].max() + 0.1, 1.0))])
        apply_chart_theme(fig_r2, title="Explained Variance (R2)", height=310)
        st.plotly_chart(fig_r2, width="stretch", config={"displayModeBar": False})

    # Interactive diagnostic inspection for chosen model
    st.markdown('<div class="sp-section-heading">Diagnostic inspection</div>', unsafe_allow_html=True)
    inspect_model = st.selectbox(
        "Inspect model diagnostics",
        options=list(metadata.get("models", {}).keys()),
        index=list(metadata.get("models", {}).keys()).index(best_name),
        key="mp_inspect_model",
    )

    if eval_df is not None and not eval_df.empty:
        col_name = _pred_col(inspect_model)
        if col_name not in eval_df.columns:
            col_name = "best_model_prediction"

        d1, d2 = st.columns(2, gap="large")
        with d1:
            lo = float(min(eval_df["actual_demand"].min(), eval_df[col_name].min())) - 5
            hi = float(max(eval_df["actual_demand"].max(), eval_df[col_name].max())) + 5
            fig_scatter = go.Figure()
            fig_scatter.add_trace(
                go.Scatter(
                    x=eval_df["actual_demand"],
                    y=eval_df[col_name],
                    mode="markers",
                    name="Holdout meal",
                    marker=dict(color=PALETTE["forest"], size=7, opacity=0.72),
                )
            )
            fig_scatter.add_trace(
                go.Scatter(
                    x=[lo, hi],
                    y=[lo, hi],
                    mode="lines",
                    name="Ideal (y = x)",
                    line=dict(color=PALETTE["terracotta"], width=1.6, dash="dash"),
                )
            )
            fig_scatter.update_xaxes(title_text="Observed demand")
            fig_scatter.update_yaxes(title_text="Predicted demand")
            apply_chart_theme(fig_scatter, title=f"Actual vs Predicted ({inspect_model})", height=320)
            st.plotly_chart(fig_scatter, width="stretch", config={"displayModeBar": False})

        with d2:
            residuals = eval_df["actual_demand"] - eval_df[col_name]
            fig_res = px.histogram(
                x=residuals,
                nbins=18,
                labels={"x": "Residual (Observed - Predicted)"},
                color_discrete_sequence=[PALETTE["sage"]],
            )
            fig_res.add_vline(x=0, line_dash="dash", line_color=PALETTE["terracotta"])
            fig_res.update_yaxes(title_text="Meal count")
            apply_chart_theme(fig_res, title="Residual Distribution (Holdout)", height=320)
            st.plotly_chart(fig_res, width="stretch", config={"displayModeBar": False})

    # Feature importance / coefficient magnitude
    try:
        pipe = load_model_pipeline(inspect_model)
        imp_df = extract_feature_importance(pipe)
        if not imp_df.empty:
            imp_plot = imp_df.sort_values("importance", ascending=True)
            fig_imp = go.Figure(
                data=[
                    go.Bar(
                        x=imp_plot["importance"],
                        y=imp_plot["feature"],
                        orientation="h",
                        marker_color=PALETTE["forest_soft"],
                    )
                ]
            )
            fig_imp.update_xaxes(title_text="Normalized relative weight", tickformat=".0%")
            apply_chart_theme(
                fig_imp,
                title=f"Top Signal Weights — {inspect_model}",
                height=340,
            )
            st.plotly_chart(fig_imp, width="stretch", config={"displayModeBar": False})
    except Exception:
        pass

    # Training metadata & scientific methodology note
    train_rng = metadata.get("train_date_range", {})
    test_rng = metadata.get("test_date_range", {})
    st.markdown('<div class="sp-section-heading">Training protocol and limitations</div>', unsafe_allow_html=True)
    with st.container(border=True):
        m1, m2 = st.columns(2)
        with m1:
            st.markdown(f"**Split strategy:** {metadata.get('split_method')}")
            st.markdown(
                f"**Training set:** {metadata.get('train_records')} rows "
                f"({train_rng.get('start')} to {train_rng.get('end')})"
            )
            st.markdown(
                f"**Testing set:** {metadata.get('test_records')} rows "
                f"({test_rng.get('start')} to {test_rng.get('end')})"
            )
        with m2:
            st.markdown(f"**Last trained (UTC):** {metadata.get('trained_at_utc')}")
            st.markdown(f"**Scikit-learn version:** {metadata.get('sklearn_version')}")
            st.markdown(f"**Random seed:** {metadata.get('random_seed')}")
        st.caption(
            "Preprocessing (median/mode imputation, standard scaling, and one-hot encoding) is fitted strictly inside "
            "each pipeline on the training fold. Because the initial dataset is synthetic, high R2 scores reflect "
            "recovery of the documented generator structure rather than real-world hostel prediction accuracy."
        )
