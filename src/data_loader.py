"""Dataset loading, schema validation, and CSV upload handling."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import pandas as pd

from src.config import (
    ACTIVE_DATA_PATH,
    HOSTEL_MENU_PATH,
    MEAL_CATEGORIES,
    MEAL_TYPES,
    POPULARITY_TIERS,
    REQUIRED_COLUMNS,
    SYNTHETIC_DATA_PATH,
    WEATHER_CONDITIONS,
)


@dataclass
class ValidationResult:
    """Structured outcome of dataset schema and content validation."""

    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    row_count: int = 0
    missing_summary: dict = field(default_factory=dict)


def load_hostel_menu(path: Path = HOSTEL_MENU_PATH) -> pd.DataFrame:
    """Load the weekly hostel mess menu template."""
    if not path.exists():
        raise FileNotFoundError(f"Hostel menu file not found at {path}.")
    df = pd.read_csv(path)
    return df


def validate_dataset(df: pd.DataFrame, require_target: bool = True) -> ValidationResult:
    """Validate columns, data types, and value ranges for a meal demand dataframe."""
    errors: List[str] = []
    warnings: List[str] = []

    if df is None or df.empty:
        return ValidationResult(
            is_valid=False,
            errors=["The dataset is empty. Provide at least one meal record."],
            row_count=0,
        )

    required = list(REQUIRED_COLUMNS)
    if not require_target and "actual_demand" in required:
        required.remove("actual_demand")

    missing_cols = [col for col in required if col not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {', '.join(missing_cols)}.")
        return ValidationResult(is_valid=False, errors=errors, row_count=len(df))

    # Date validation
    parsed_dates = pd.to_datetime(df["date"], errors="coerce")
    bad_dates = int(parsed_dates.isna().sum())
    if bad_dates > 0:
        if bad_dates == len(df):
            errors.append("Column 'date' contains no valid dates. Use YYYY-MM-DD format.")
        else:
            warnings.append(
                f"{bad_dates} row(s) have unparseable dates and will be dropped during cleaning."
            )

    # Numeric validations
    for num_col in ["expected_attendance", "actual_demand"]:
        if num_col not in df.columns:
            continue
        series = pd.to_numeric(df[num_col], errors="coerce")
        invalid_count = int(series.isna().sum())
        if invalid_count == len(df):
            errors.append(f"Column '{num_col}' must contain numeric values.")
        elif invalid_count > 0:
            warnings.append(
                f"{invalid_count} row(s) have missing or non-numeric '{num_col}' values."
            )
        neg_count = int((series < 0).sum())
        if neg_count > 0:
            errors.append(f"Column '{num_col}' contains {neg_count} negative value(s).")

    # Meal type checks
    valid_meal_values = {m.lower() for m in MEAL_TYPES}
    observed_meals = set(df["meal_type"].dropna().astype(str).str.strip().str.lower())
    unexpected_meals = observed_meals - valid_meal_values
    if unexpected_meals:
        warnings.append(
            f"Unexpected meal_type values detected: {', '.join(sorted(unexpected_meals))}. "
            f"Standard values are {', '.join(MEAL_TYPES)}."
        )

    # Category checks
    valid_cat_values = {c.lower() for c in MEAL_CATEGORIES}
    observed_cats = set(df["meal_category"].dropna().astype(str).str.strip().str.lower())
    unexpected_cats = observed_cats - valid_cat_values
    if unexpected_cats:
        warnings.append(
            f"Unrecognized meal_category values: {', '.join(sorted(unexpected_cats))}. "
            "The encoder will handle them safely."
        )

    if require_target and len(df) < 30:
        warnings.append(
            "Dataset contains fewer than 30 rows. Model metrics on a small holdout split may be unreliable."
        )

    # Duplicate service check
    dup_count = int(df.duplicated(subset=["date", "meal_type"]).sum())
    if dup_count > 0:
        warnings.append(
            f"Detected {dup_count} duplicate (date, meal_type) record(s). "
            "Cleaning keeps the last record per meal service."
        )

    missing_summary = {
        col: int(count) for col, count in df.isna().sum().items() if int(count) > 0
    }

    return ValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        row_count=len(df),
        missing_summary=missing_summary,
    )


def load_active_dataset() -> Tuple[pd.DataFrame, bool]:
    """Load the active dataset used by the app. Returns (dataframe, is_synthetic)."""
    if ACTIVE_DATA_PATH.exists():
        df = pd.read_csv(ACTIVE_DATA_PATH)
    elif SYNTHETIC_DATA_PATH.exists():
        df = pd.read_csv(SYNTHETIC_DATA_PATH)
    else:
        raise FileNotFoundError(
            "No dataset found. Run 'python scripts/train_models.py' to generate "
            "the synthetic demonstration dataset and train models."
        )

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    is_synthetic = True
    if "data_source" in df.columns:
        sources = set(df["data_source"].dropna().astype(str).str.lower().unique())
        is_synthetic = sources.issubset({"synthetic"}) or len(sources) == 0

    return df, is_synthetic


def infer_default_context(df: pd.DataFrame) -> dict:
    """Compute sensible default form values from the active dataset."""
    defaults = {
        "expected_attendance": 220,
        "temperature_c": 24.0,
        "weather_condition": WEATHER_CONDITIONS[0],
        "popularity_tier": POPULARITY_TIERS[1],
    }
    if df is not None and not df.empty:
        if "expected_attendance" in df.columns:
            med = pd.to_numeric(df["expected_attendance"], errors="coerce").median()
            if pd.notna(med):
                defaults["expected_attendance"] = int(round(float(med)))
        if "temperature_c" in df.columns:
            med_t = pd.to_numeric(df["temperature_c"], errors="coerce").median()
            if pd.notna(med_t):
                defaults["temperature_c"] = round(float(med_t), 1)
    return defaults
