"""Data cleaning and scikit-learn preprocessing pipeline construction."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import TARGET_COLUMN
from src.feature_engineering import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def clean_dataset(df: pd.DataFrame, data_source: str | None = None) -> pd.DataFrame:
    """Clean raw meal demand records before splitting or feature engineering.

    Cleaning handles formatting, duplicate meal services, and unparseable rows.
    Statistical imputation and scaling remain strictly inside the sklearn Pipeline
    so they are fitted on the training split only.
    """
    cleaned = df.copy()
    cleaned.columns = [str(c).strip() for c in cleaned.columns]

    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
    cleaned = cleaned.dropna(subset=["date"]).copy()

    # Standardize text fields
    for text_col in ["meal_type", "meal_category", "popularity_tier", "weather_condition"]:
        if text_col in cleaned.columns:
            cleaned[text_col] = cleaned[text_col].astype(str).str.strip().str.title()
            cleaned.loc[cleaned[text_col].isin(["Nan", "None", ""]), text_col] = pd.NA

    if "menu_items" in cleaned.columns:
        cleaned["menu_items"] = cleaned["menu_items"].fillna("Standard Meal").astype(str).str.strip()

    # Derive weekday from parsed date if missing
    derived_weekday = cleaned["date"].dt.day_name()
    if "day_of_week" not in cleaned.columns:
        cleaned["day_of_week"] = derived_weekday
    else:
        cleaned["day_of_week"] = cleaned["day_of_week"].astype(str).str.strip().str.title()
        cleaned.loc[cleaned["day_of_week"].isin(["Nan", "None", ""]), "day_of_week"] = derived_weekday

    # Ensure numeric fields are typed properly
    for num_col in [
        "expected_attendance",
        "temperature_c",
        "is_weekend",
        "is_exam_period",
        "special_event",
        "prepared_quantity",
        "measured_leftover",
        TARGET_COLUMN,
    ]:
        if num_col in cleaned.columns:
            cleaned[num_col] = pd.to_numeric(cleaned[num_col], errors="coerce")

    if TARGET_COLUMN in cleaned.columns:
        cleaned = cleaned.dropna(subset=[TARGET_COLUMN]).copy()
        cleaned = cleaned[cleaned[TARGET_COLUMN] >= 0].copy()
        cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].round().astype(int)

    if "expected_attendance" in cleaned.columns:
        cleaned = cleaned.dropna(subset=["expected_attendance"]).copy()
        cleaned = cleaned[cleaned["expected_attendance"] >= 0].copy()
        cleaned["expected_attendance"] = cleaned["expected_attendance"].round().astype(int)

    if "is_weekend" not in cleaned.columns:
        cleaned["is_weekend"] = (cleaned["date"].dt.day_of_week >= 5).astype(int)

    for flag_col in ["is_exam_period", "special_event"]:
        if flag_col not in cleaned.columns:
            cleaned[flag_col] = 0
        else:
            cleaned[flag_col] = cleaned[flag_col].fillna(0).clip(0, 1).astype(int)

    if "popularity_tier" not in cleaned.columns:
        cleaned["popularity_tier"] = "Medium"
    if "weather_condition" not in cleaned.columns:
        cleaned["weather_condition"] = "Clear"
    if "temperature_c" not in cleaned.columns:
        cleaned["temperature_c"] = 24.0

    # Keep the latest entry if duplicate (date, meal_type) rows exist
    cleaned = cleaned.sort_values(["date", "meal_type"]).drop_duplicates(
        subset=["date", "meal_type"], keep="last"
    )

    if data_source is not None:
        cleaned["data_source"] = data_source
    elif "data_source" not in cleaned.columns:
        cleaned["data_source"] = "user_provided"

    cleaned["date"] = cleaned["date"].dt.strftime("%Y-%m-%d")
    return cleaned.reset_index(drop=True)


def build_preprocessor() -> ColumnTransformer:
    """Build a scikit-learn ColumnTransformer for numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
