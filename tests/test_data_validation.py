"""Tests for dataset schema validation and error handling."""

from __future__ import annotations

import pandas as pd

from src.data_loader import validate_dataset


def test_validate_empty_dataframe():
    res = validate_dataset(pd.DataFrame())
    assert not res.is_valid
    assert len(res.errors) >= 1


def test_validate_missing_required_columns():
    df = pd.DataFrame({"date": ["2026-10-01"], "meal_type": ["Lunch"]})
    res = validate_dataset(df)
    assert not res.is_valid
    assert "Missing required columns" in res.errors[0]


def test_validate_negative_values_rejected():
    df = pd.DataFrame(
        {
            "date": ["2026-10-01"],
            "meal_type": ["Lunch"],
            "menu_items": ["Daal and Roti"],
            "meal_category": ["Vegetarian"],
            "expected_attendance": [200],
            "actual_demand": [-5],
        }
    )
    res = validate_dataset(df)
    assert not res.is_valid
    assert any("negative" in err.lower() for err in res.errors)


def test_validate_valid_dataset_passes():
    df = pd.DataFrame(
        {
            "date": [f"2026-10-{d:02d}" for d in range(1, 31)],
            "meal_type": ["Lunch"] * 30,
            "menu_items": ["Daal Chawal"] * 30,
            "meal_category": ["Vegetarian"] * 30,
            "expected_attendance": [210] * 30,
            "actual_demand": [165] * 30,
        }
    )
    res = validate_dataset(df)
    assert res.is_valid
    assert len(res.errors) == 0
