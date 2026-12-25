"""Inference utilities for loading persisted pipelines and generating predictions."""

from __future__ import annotations

import json
from datetime import date
from typing import Dict, Any, Optional

import joblib
import pandas as pd

from src.config import (
    BEST_MODEL_PATH,
    DEFAULT_SAFETY_MARGIN_PCT,
    EVALUATION_PREDICTIONS_PATH,
    METADATA_PATH,
    MODEL_FILENAMES,
    MODELS_DIR,
)
from src.metrics import calculate_suggested_preparation


def artifacts_exist() -> bool:
    """Return True if metadata and at least the best trained model exist on disk."""
    return METADATA_PATH.exists() and BEST_MODEL_PATH.exists()


def load_metadata() -> Optional[Dict[str, Any]]:
    """Load saved training metadata JSON, or return None if unavailable."""
    if not METADATA_PATH.exists():
        return None
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_evaluation_predictions() -> Optional[pd.DataFrame]:
    """Load chronological holdout test predictions generated during training."""
    if not EVALUATION_PREDICTIONS_PATH.exists():
        return None
    df = pd.read_csv(EVALUATION_PREDICTIONS_PATH)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def load_model_pipeline(model_name: str | None = None):
    """Load a persisted scikit-learn pipeline by name (or the selected best model)."""
    if model_name is None or model_name == "Best Model":
        if not BEST_MODEL_PATH.exists():
            raise FileNotFoundError(
                "Trained model not found. Run 'python scripts/train_models.py' first."
            )
        return joblib.load(BEST_MODEL_PATH)

    filename = MODEL_FILENAMES.get(model_name)
    if filename is None:
        raise ValueError(f"Unknown model name: {model_name}.")
    path = MODELS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Saved pipeline for '{model_name}' not found at {path}."
        )
    return joblib.load(path)


def validate_prediction_inputs(payload: Dict[str, Any]) -> None:
    """Validate user-provided prediction inputs before inference."""
    if "expected_attendance" not in payload:
        raise ValueError("Expected student attendance is required.")
    attendance = float(payload["expected_attendance"])
    if attendance <= 0:
        raise ValueError("Expected student attendance must be greater than zero.")
    if attendance > 5000:
        raise ValueError("Expected student attendance exceeds the supported range (1 to 5,000).")

    if "temperature_c" in payload:
        temp = float(payload["temperature_c"])
        if temp < -15 or temp > 55:
            raise ValueError("Temperature must be between -15 C and 55 C.")

    meal_type = str(payload.get("meal_type", "")).strip().title()
    if meal_type not in {"Breakfast", "Lunch", "Dinner"}:
        raise ValueError("Meal type must be Breakfast, Lunch, or Dinner.")


def build_input_frame(payload: Dict[str, Any]) -> pd.DataFrame:
    """Convert a dictionary of prediction inputs into a single-row dataframe."""
    meal_date = payload.get("date", date.today())
    parsed_date = pd.to_datetime(meal_date)
    day_of_week = payload.get("day_of_week") or parsed_date.day_name()
    is_weekend = 1 if str(day_of_week).strip().title() in {"Saturday", "Sunday"} else 0

    record = {
        "date": parsed_date.strftime("%Y-%m-%d"),
        "day_of_week": str(day_of_week).strip().title(),
        "meal_type": str(payload.get("meal_type", "Lunch")).strip().title(),
        "menu_items": str(payload.get("menu_items", "Standard Meal")).strip() or "Standard Meal",
        "meal_category": str(payload.get("meal_category", "Standard")).strip().title(),
        "popularity_tier": str(payload.get("popularity_tier", "Medium")).strip().title(),
        "expected_attendance": int(round(float(payload.get("expected_attendance", 220)))),
        "weather_condition": str(payload.get("weather_condition", "Clear")).strip().title(),
        "temperature_c": float(payload.get("temperature_c", 24.0)),
        "is_weekend": int(payload.get("is_weekend", is_weekend)),
        "is_exam_period": int(bool(payload.get("is_exam_period", False))),
        "special_event": int(bool(payload.get("special_event", False))),
    }
    return pd.DataFrame([record])


def predict_meal_demand(
    payload: Dict[str, Any],
    model_name: str | None = None,
    safety_margin_pct: float = DEFAULT_SAFETY_MARGIN_PCT,
) -> Dict[str, Any]:
    """Run validated inference through the saved pipeline and compute prep guidance."""
    validate_prediction_inputs(payload)
    metadata = load_metadata()
    if metadata is None:
        raise FileNotFoundError(
            "Model metadata missing. Train the models using 'python scripts/train_models.py'."
        )

    resolved_model_name = (
        metadata["best_model_name"]
        if (model_name is None or model_name == "Best Model")
        else model_name
    )

    pipeline = load_model_pipeline(resolved_model_name)
    input_df = build_input_frame(payload)

    raw_pred = float(pipeline.predict(input_df)[0])
    predicted_demand = max(raw_pred, 0.0)
    predicted_rounded = int(round(predicted_demand))
    suggested_prep = calculate_suggested_preparation(predicted_demand, safety_margin_pct)
    buffer_portions = suggested_prep - predicted_rounded

    model_metrics = metadata.get("models", {}).get(resolved_model_name, {}).get("metrics", {})

    return {
        "model_name": resolved_model_name,
        "predicted_demand": round(predicted_demand, 1),
        "predicted_portions": predicted_rounded,
        "suggested_preparation": suggested_prep,
        "safety_margin_pct": float(safety_margin_pct),
        "buffer_portions": max(buffer_portions, 0),
        "attendance_capture_pct": round(
            (predicted_demand / max(float(input_df.loc[0, "expected_attendance"]), 1.0)) * 100.0,
            1,
        ),
        "model_mae": model_metrics.get("mae"),
        "model_rmse": model_metrics.get("rmse"),
        "is_synthetic": bool(metadata.get("is_synthetic", True)),
        "normalized_input": input_df.iloc[0].to_dict(),
    }


def predict_all_models(
    payload: Dict[str, Any], safety_margin_pct: float = DEFAULT_SAFETY_MARGIN_PCT
) -> pd.DataFrame:
    """Compare predictions from all three saved models on the exact same input."""
    validate_prediction_inputs(payload)
    input_df = build_input_frame(payload)
    metadata = load_metadata() or {}
    best_name = metadata.get("best_model_name")

    rows = []
    for name in MODEL_FILENAMES.keys():
        path = MODELS_DIR / MODEL_FILENAMES[name]
        if not path.exists():
            continue
        pipe = joblib.load(path)
        pred = max(float(pipe.predict(input_df)[0]), 0.0)
        rows.append(
            {
                "Model": name,
                "Predicted Demand": round(pred, 1),
                "Suggested Prep": calculate_suggested_preparation(pred, safety_margin_pct),
                "Selected Best": "Yes" if name == best_name else "No",
            }
        )
    return pd.DataFrame(rows)
