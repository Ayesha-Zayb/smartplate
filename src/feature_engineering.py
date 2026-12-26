"""Leakage-free feature engineering transformer shared between training and inference."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

POPULARITY_SCORE_MAP = {
    "Low": 1.0,
    "Medium": 2.0,
    "High": 3.0,
}

MEAL_TYPE_ORDER_MAP = {
    "Breakfast": 0,
    "Lunch": 1,
    "Dinner": 2,
}

WEEKDAY_NUM_MAP = {
    "Monday": 0,
    "Tuesday": 1,
    "Wednesday": 2,
    "Thursday": 3,
    "Friday": 4,
    "Saturday": 5,
    "Sunday": 6,
}

NUMERIC_FEATURES = [
    "expected_attendance",
    "temperature_c",
    "is_weekend",
    "is_exam_period",
    "special_event",
    "month",
    "day_of_month",
    "day_of_week_sin",
    "day_of_week_cos",
    "menu_item_count",
    "is_special_meal",
    "popularity_score",
    "meal_type_index",
]

CATEGORICAL_FEATURES = [
    "day_of_week",
    "meal_type",
    "meal_category",
    "popularity_tier",
    "weather_condition",
]


def _count_menu_items(text: object) -> int:
    """Estimate number of distinct dishes listed in a menu string."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return 1
    cleaned = str(text).replace(" with ", ",").replace(" and ", ",")
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    return max(len(parts), 1)


class MealFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create deterministic calendar, menu, and operational features with zero target leakage."""

    def fit(self, X: pd.DataFrame, y=None):
        """Stateless transformer: nothing to learn from the target."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Parse dates safely and fill calendar signals
        if "date" in df.columns:
            parsed_dates = pd.to_datetime(df["date"], errors="coerce")
        else:
            parsed_dates = pd.Series(pd.NaT, index=df.index)

        if "day_of_week" not in df.columns:
            df["day_of_week"] = parsed_dates.dt.day_name()
        else:
            derived_day = parsed_dates.dt.day_name()
            df["day_of_week"] = df["day_of_week"].where(df["day_of_week"].notna(), derived_day)

        df["day_of_week"] = df["day_of_week"].astype(str).str.strip().str.title()
        df["month"] = parsed_dates.dt.month.fillna(6).astype(int)
        df["day_of_month"] = parsed_dates.dt.day.fillna(15).astype(int)

        weekday_num = df["day_of_week"].map(WEEKDAY_NUM_MAP).fillna(
            parsed_dates.dt.day_of_week.fillna(0)
        )
        df["day_of_week_sin"] = np.sin(2.0 * np.pi * weekday_num / 7.0)
        df["day_of_week_cos"] = np.cos(2.0 * np.pi * weekday_num / 7.0)

        if "is_weekend" not in df.columns:
            df["is_weekend"] = (weekday_num >= 5).astype(int)
        else:
            df["is_weekend"] = pd.to_numeric(df["is_weekend"], errors="coerce").fillna(
                (weekday_num >= 5).astype(int)
            ).astype(int)

        # Normalize standard categorical inputs
        df["meal_type"] = df.get("meal_type", pd.Series("Lunch", index=df.index)).astype(str).str.strip().str.title()
        df["meal_category"] = df.get("meal_category", pd.Series("Standard", index=df.index)).astype(str).str.strip().str.title()
        df["popularity_tier"] = df.get("popularity_tier", pd.Series("Medium", index=df.index)).fillna("Medium").astype(str).str.strip().str.title()
        df["weather_condition"] = df.get("weather_condition", pd.Series("Clear", index=df.index)).fillna("Clear").astype(str).str.strip().str.title()

        # Numeric operational inputs
        df["expected_attendance"] = pd.to_numeric(
            df.get("expected_attendance", pd.Series(np.nan, index=df.index)),
            errors="coerce",
        )
        df["temperature_c"] = pd.to_numeric(
            df.get("temperature_c", pd.Series(24.0, index=df.index)),
            errors="coerce",
        )
        df["is_exam_period"] = pd.to_numeric(
            df.get("is_exam_period", pd.Series(0, index=df.index)),
            errors="coerce",
        ).fillna(0).astype(int)
        df["special_event"] = pd.to_numeric(
            df.get("special_event", pd.Series(0, index=df.index)),
            errors="coerce",
        ).fillna(0).astype(int)

        # Menu-derived signals
        menu_series = df.get("menu_items", pd.Series("", index=df.index))
        df["menu_item_count"] = menu_series.apply(_count_menu_items).astype(int)
        df["is_special_meal"] = (df["meal_category"] == "Special").astype(int)
        df["popularity_score"] = df["popularity_tier"].map(POPULARITY_SCORE_MAP).fillna(2.0)
        df["meal_type_index"] = df["meal_type"].map(MEAL_TYPE_ORDER_MAP).fillna(1).astype(int)

        return df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
