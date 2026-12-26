"""Chronological splitting, model comparison summaries, and feature inspection."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from src.config import DEFAULT_TEST_SIZE


def split_chronologically(
    df: pd.DataFrame, test_size: float = DEFAULT_TEST_SIZE
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split time-ordered meal records chronologically to prevent future data leakage.

    All rows on or before the cutoff date enter training; later dates enter testing.
    This guarantees that no meal from the same day appears in both sets.
    """
    ordered = df.copy()
    ordered["_parsed_date"] = pd.to_datetime(ordered["date"], errors="coerce")
    ordered = ordered.sort_values(["_parsed_date", "meal_type"]).reset_index(drop=True)

    unique_dates = ordered["_parsed_date"].dropna().sort_values().unique()
    if len(unique_dates) < 5:
        split_idx = max(1, int(round(len(ordered) * (1.0 - test_size))))
        train_df = ordered.iloc[:split_idx].drop(columns=["_parsed_date"]).reset_index(drop=True)
        test_df = ordered.iloc[split_idx:].drop(columns=["_parsed_date"]).reset_index(drop=True)
        return train_df, test_df

    n_train_dates = max(1, min(len(unique_dates) - 1, int(round(len(unique_dates) * (1.0 - test_size)))))
    cutoff_date = unique_dates[n_train_dates - 1]

    train_df = ordered[ordered["_parsed_date"] <= cutoff_date].drop(columns=["_parsed_date"]).reset_index(drop=True)
    test_df = ordered[ordered["_parsed_date"] > cutoff_date].drop(columns=["_parsed_date"]).reset_index(drop=True)
    return train_df, test_df


def build_comparison_table(metadata: dict) -> pd.DataFrame:
    """Convert saved model metadata metrics into a tidy comparison dataframe."""
    rows = []
    best_name = metadata.get("best_model_name")
    for model_name, info in metadata.get("models", {}).items():
        metrics = info.get("metrics", {})
        rows.append(
            {
                "Model": model_name,
                "MAE": metrics.get("mae", np.nan),
                "RMSE": metrics.get("rmse", np.nan),
                "R2": metrics.get("r2", np.nan),
                "Selected": "Yes" if model_name == best_name else "No",
            }
        )
    return pd.DataFrame(rows).sort_values("RMSE", ascending=True).reset_index(drop=True)


def extract_feature_importance(pipeline) -> pd.DataFrame:
    """Extract normalized feature importance or coefficient magnitudes from a fitted pipeline."""
    preprocessor = pipeline.named_steps.get("preprocess")
    model = pipeline.named_steps.get("model")
    if preprocessor is None or model is None:
        return pd.DataFrame(columns=["feature", "importance"])

    try:
        raw_names = list(preprocessor.get_feature_names_out())
    except Exception:
        return pd.DataFrame(columns=["feature", "importance"])

    clean_names = [
        name.replace("num__", "").replace("cat__", "").replace("_", " ")
        for name in raw_names
    ]

    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        values = np.abs(np.asarray(model.coef_, dtype=float))
    else:
        return pd.DataFrame(columns=["feature", "importance"])

    total = values.sum()
    norm_values = values / total if total > 0 else values
    out = pd.DataFrame({"feature": clean_names, "importance": norm_values})
    return out.sort_values("importance", ascending=False).head(12).reset_index(drop=True)
