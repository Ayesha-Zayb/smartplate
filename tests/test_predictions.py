"""Tests for model artifact loading, inference, validation, and waste formulas."""

from __future__ import annotations

import pytest

from src.metrics import (
    calculate_preparation_efficiency,
    calculate_shortage,
    calculate_suggested_preparation,
    calculate_surplus,
)
from src.predict import (
    artifacts_exist,
    load_metadata,
    predict_all_models,
    predict_meal_demand,
)


def _valid_payload() -> dict:
    return {
        "date": "2026-12-26",
        "meal_type": "Dinner",
        "menu_items": "Chicken Qorma and Naan",
        "meal_category": "Special",
        "popularity_tier": "High",
        "expected_attendance": 210,
        "weather_condition": "Clear",
        "temperature_c": 19.0,
        "is_exam_period": False,
        "special_event": False,
    }


def test_surplus_shortage_efficiency_formulas():
    assert calculate_surplus(120, 100) == 20
    assert calculate_surplus(90, 100) == 0
    assert calculate_shortage(90, 100) == 10
    assert calculate_shortage(120, 100) == 0
    assert calculate_suggested_preparation(100, 5.0) == 105
    assert calculate_preparation_efficiency(90, 100) == 90.0
    assert calculate_preparation_efficiency(110, 100) == 100.0
    assert calculate_preparation_efficiency(50, 0) == 0.0


def test_trained_artifacts_present():
    assert artifacts_exist(), "Run scripts/train_models.py before running prediction tests."
    meta = load_metadata()
    assert meta is not None
    assert meta["best_model_name"] in meta["models"]
    assert set(meta["models"].keys()) == {
        "Linear Regression",
        "Decision Tree Regressor",
        "Random Forest Regressor",
    }


def test_prediction_pipeline_produces_valid_output():
    res = predict_meal_demand(_valid_payload(), safety_margin_pct=5.0)
    assert res["predicted_portions"] > 0
    assert res["suggested_preparation"] >= res["predicted_portions"]
    assert res["buffer_portions"] == res["suggested_preparation"] - res["predicted_portions"]


def test_prediction_rejects_invalid_attendance():
    bad = _valid_payload()
    bad["expected_attendance"] = 0
    with pytest.raises(ValueError):
        predict_meal_demand(bad)


def test_predict_all_models_returns_three_rows():
    df = predict_all_models(_valid_payload(), safety_margin_pct=5.0)
    assert len(df) == 3
    assert set(df["Model"]) == {
        "Linear Regression",
        "Decision Tree Regressor",
        "Random Forest Regressor",
    }
