"""Dataset inspection, diagnostics, correlation analysis, and validated CSV upload."""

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
from src.config import COLUMN_DESCRIPTIONS, PALETTE, REQUIRED_COLUMNS
from src.data_loader import load_active_dataset, load_hostel_menu, validate_dataset
from src.predict import load_metadata
from src.train import train_and_persist_models


def render_data_explorer() -> None:
    """Inspect active dataset, inspect hostel menu template, and upload validated CSV data."""
    render_page_header(
        title="Data Explorer",
        subtitle="Inspect schema, missing values, distributions, and replace the active dataset with real CSV observations.",
        eyebrow="Data Transparency",
    )

    try:
        df, is_synthetic = load_active_dataset()
    except FileNotFoundError as exc:
        st.warning(str(exc))
        df = pd.DataFrame()
        is_synthetic = True

    metadata = load_metadata() or {}
    render_data_source_notice(
        is_synthetic=metadata.get("is_synthetic", is_synthetic),
        data_source=metadata.get("data_source", "synthetic"),
    )

    tab_inspect, tab_stats, tab_upload, tab_menu = st.tabs(
        ["Dataset Preview", "Distributions & Correlations", "Upload CSV & Retrain", "Hostel Menu Template"]
    )

    with tab_inspect:
        if df.empty:
            st.info("No active dataset available.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Total records", f"{len(df):,}")
            c2.metric("Columns", f"{df.shape[1]}")
            c3.metric("Missing cells", f"{int(df.isna().sum().sum())}")

            st.markdown('<div class="sp-section-heading">Sample records</div>', unsafe_allow_html=True)
            preview_df = df.copy()
            if "date" in preview_df.columns:
                preview_df["date"] = preview_df["date"].dt.strftime("%Y-%m-%d")
            st.dataframe(preview_df.head(50), width="stretch", hide_index=True)

            st.markdown('<div class="sp-section-heading">Schema and missing-value analysis</div>', unsafe_allow_html=True)
            schema_rows = []
            for col in df.columns:
                miss_cnt = int(df[col].isna().sum())
                miss_pct = round((miss_cnt / max(len(df), 1)) * 100.0, 2)
                schema_rows.append(
                    {
                        "Column": col,
                        "Type": str(df[col].dtype),
                        "Missing Count": miss_cnt,
                        "Missing (%)": miss_pct,
                        "Description": COLUMN_DESCRIPTIONS.get(col, "Additional dataset column."),
                    }
                )
            st.dataframe(pd.DataFrame(schema_rows), width="stretch", hide_index=True)

    with tab_stats:
        if df.empty:
            st.info("No active dataset available.")
        else:
            numeric_cols = [c for c in df.select_dtypes(include="number").columns if c != "data_source"]
            if numeric_cols:
                st.markdown('<div class="sp-section-heading" style="margin-top:0;">Descriptive statistics</div>', unsafe_allow_html=True)
                st.dataframe(df[numeric_cols].describe().round(2).T, width="stretch")

                col_l, col_r = st.columns(2, gap="large")
                with col_l:
                    selected_num = st.selectbox(
                        "Inspect feature distribution",
                        options=numeric_cols,
                        index=numeric_cols.index("actual_demand") if "actual_demand" in numeric_cols else 0,
                    )
                    fig_hist = px.histogram(
                        df,
                        x=selected_num,
                        nbins=22,
                        color_discrete_sequence=[PALETTE["forest_soft"]],
                    )
                    fig_hist.update_yaxes(title_text="Count")
                    apply_chart_theme(fig_hist, title=f"Distribution: {selected_num}", height=305)
                    st.plotly_chart(fig_hist, width="stretch", config={"displayModeBar": False})

                with col_r:
                    corr_df = df[numeric_cols].corr().round(2)
                    fig_corr = go.Figure(
                        data=go.Heatmap(
                            z=corr_df.values,
                            x=corr_df.columns,
                            y=corr_df.index,
                            colorscale=[
                                [0.0, PALETTE["terracotta"]],
                                [0.5, "#F7F6F0"],
                                [1.0, PALETTE["forest"]],
                            ],
                            zmin=-1,
                            zmax=1,
                            text=corr_df.values,
                            texttemplate="%{text:.2f}",
                            textfont=dict(size=10),
                        )
                    )
                    apply_chart_theme(fig_corr, title="Numeric Correlation Matrix", height=340)
                    fig_corr.update_xaxes(tickangle=-30)
                    st.plotly_chart(fig_corr, width="stretch", config={"displayModeBar": False})

    with tab_upload:
        st.markdown(
            f"""
            <p style="font-size:0.9rem; color:#777A70; line-height:1.55;">
              Upload a CSV dataset to validate its schema and optionally retrain all three models.
              Required columns: <code>{', '.join(REQUIRED_COLUMNS)}</code>.
            </p>
            """,
            unsafe_allow_html=True,
        )

        uploaded_file = st.file_uploader(
            "Select a CSV file",
            type=["csv"],
            key="de_csv_uploader",
        )

        if uploaded_file is not None:
            try:
                upload_df = pd.read_csv(uploaded_file)
            except Exception as exc:
                st.error(f"Could not parse the uploaded CSV file: {exc}")
                upload_df = None

            if upload_df is not None:
                result = validate_dataset(upload_df, require_target=True)
                if result.is_valid:
                    st.success(f"Schema check passed ({result.row_count} rows).")
                else:
                    for err in result.errors:
                        st.error(err)

                for warn in result.warnings:
                    st.warning(warn)

                st.dataframe(upload_df.head(15), width="stretch", hide_index=True)

                if result.is_valid:
                    source_tag = st.text_input(
                        "Dataset source label",
                        value="hostel_observations",
                        help="Label displayed in banners to indicate data provenance.",
                    )
                    if st.button("Validate & Retrain All Models", type="primary"):
                        with st.spinner("Training Linear Regression, Decision Tree, and Random Forest pipelines..."):
                            try:
                                new_meta = train_and_persist_models(
                                    df=upload_df,
                                    data_source_label=source_tag.strip() or "user_provided",
                                )
                                st.success(
                                    f"Models retrained on {new_meta['total_records']} records. "
                                    f"Selected best model: {new_meta['best_model_name']}."
                                )
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Retraining failed: {exc}")

        st.markdown("<hr class='sp-divider'>", unsafe_allow_html=True)
        st.markdown('<div class="sp-section-heading" style="margin-top:0;">Restore demonstration dataset</div>', unsafe_allow_html=True)
        st.caption(
            "If you previously trained on a test upload, you can restore the reproducible synthetic "
            "demonstration dataset and retrain all three models."
        )
        if st.button("Restore Synthetic Demo Dataset", type="secondary"):
            with st.spinner("Restoring synthetic demonstration dataset and retraining..."):
                try:
                    new_meta = train_and_persist_models(df=None, data_source_label="synthetic")
                    st.success(
                        f"Synthetic dataset restored ({new_meta['total_records']} records). "
                        f"Best model: {new_meta['best_model_name']}."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Restore failed: {exc}")

    with tab_menu:
        st.markdown(
            "<p style='font-size:0.9rem; color:#777A70; line-height:1.55;'>"
            "This illustrative weekly hostel menu anchors Demand Studio defaults and synthetic generation. "
            "Replace <code>data/raw/hostel_menu.csv</code> with your actual hostel menu to adapt the workspace.</p>",
            unsafe_allow_html=True,
        )
        try:
            menu_df = load_hostel_menu()
            st.dataframe(menu_df, width="stretch", hide_index=True)
        except FileNotFoundError as exc:
            st.error(str(exc))
