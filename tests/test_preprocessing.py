"""Tests for cleaning, feature engineering, and preprocessing pipeline consistency."""

from __future__ import annotations

import pandas as pd

from src.feature_engineering import CATEGORICAL_FEATURES, NUMERIC_FEATURES, MealFeatureEngineer
from src.preprocessing import build_preprocessor, clean_dataset


def _sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2026-11-02", "2026-11-02", "2026-11-03"],
            "meal_type": [" breakfast ", "Breakfast", "Dinner"],
            "menu_items": ["Paratha and Omelette with Tea", "Paratha and Omelette with Tea", "Chicken Karahi and Naan"],
            "meal_category": ["standard", "Standard", "Special"],
            "expected_attendance": [220, 225, 210],
            "actual_demand": [150, 152, 198],
        }
    )


def test_clean_dataset_deduplicates_and_normalizes():
    cleaned = clean_dataset(_sample_raw_df(), data_source="unit_test")
    # Duplicate Breakfast on 2026-11-02 should collapse to the last row
    assert len(cleaned) == 2
    assert set(cleaned["meal_type"]) == {"Breakfast", "Dinner"}
    assert set(cleaned["data_source"]) == {"unit_test"}


def test_feature_engineer_outputs_expected_columns_without_target():
    cleaned = clean_dataset(_sample_raw_df())
    engineer = MealFeatureEngineer()
    features = engineer.fit_transform(cleaned.drop(columns=["actual_demand"]))
    expected = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    assert expected == set(features.columns)
    assert "actual_demand" not in features.columns
    assert features["menu_item_count"].min() >= 1


def test_preprocessor_handles_unseen_categories():
    cleaned = clean_dataset(_sample_raw_df())
    engineer = MealFeatureEngineer()
    X_train = engineer.fit_transform(cleaned.drop(columns=["actual_demand"]))
    pre = build_preprocessor()
    mat_train = pre.fit_transform(X_train)
    assert mat_train.shape[0] == len(X_train)

    unseen = pd.DataFrame(
        {
            "date": ["2026-11-04"],
            "meal_type": ["Dinner"],
            "menu_items": ["Custom Dish"],
            "meal_category": ["UnseenCategory"],
            "popularity_tier": ["Medium"],
            "expected_attendance": [200],
            "weather_condition": ["Foggy"],
            "temperature_c": [19.0],
        }
    )
    X_new = engineer.transform(unseen)
    mat_new = pre.transform(X_new)
    assert mat_new.shape[1] == mat_train.shape[1]
