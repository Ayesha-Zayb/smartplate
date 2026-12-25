"""Reproducible training pipeline for Linear Regression, Decision Tree, and Random Forest."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.config import (
    ACTIVE_DATA_PATH,
    BEST_MODEL_PATH,
    DATASET_SUMMARY_PATH,
    DEFAULT_TEST_SIZE,
    EVALUATION_PREDICTIONS_PATH,
    METADATA_PATH,
    MODEL_FILENAMES,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    SYNTHETIC_DATA_PATH,
    TARGET_COLUMN,
)
from src.data_loader import validate_dataset
from src.evaluation import split_chronologically
from src.feature_engineering import MealFeatureEngineer
from src.metrics import calculate_regression_metrics
from src.preprocessing import build_preprocessor, clean_dataset
from src.synthetic_data import GENERATION_ASSUMPTIONS, generate_synthetic_dataset

INPUT_COLUMNS = [
    "date",
    "day_of_week",
    "meal_type",
    "menu_items",
    "meal_category",
    "popularity_tier",
    "expected_attendance",
    "weather_condition",
    "temperature_c",
    "is_weekend",
    "is_exam_period",
    "special_event",
]


def _build_candidate_models(seed: int = RANDOM_SEED) -> Dict[str, Any]:
    """Instantiate the three required regression models with sensible defaults."""
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(
            max_depth=8,
            min_samples_leaf=5,
            random_state=seed,
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=220,
            max_depth=12,
            min_samples_leaf=3,
            random_state=seed,
            n_jobs=-1,
        ),
    }


def _model_column_name(model_name: str) -> str:
    return f"pred_{model_name.lower().replace(' ', '_')}"


def train_and_persist_models(
    df: pd.DataFrame | None = None,
    data_source_label: str = "synthetic",
    test_size: float = DEFAULT_TEST_SIZE,
    seed: int = RANDOM_SEED,
    save_active_path: Path = ACTIVE_DATA_PATH,
) -> Dict[str, Any]:
    """Train, chronologically evaluate, compare, and persist all three ML pipelines."""
    if df is None:
        if not SYNTHETIC_DATA_PATH.exists():
            raw_df = generate_synthetic_dataset(seed=seed)
        else:
            raw_df = pd.read_csv(SYNTHETIC_DATA_PATH)
        data_source_label = "synthetic"
    else:
        raw_df = df.copy()

    validation = validate_dataset(raw_df, require_target=True)
    if not validation.is_valid:
        raise ValueError(f"Dataset validation failed: {'; '.join(validation.errors)}")

    cleaned_df = clean_dataset(raw_df, data_source=data_source_label)
    if len(cleaned_df) < 15:
        raise ValueError(
            f"At least 15 valid records are required for training; found {len(cleaned_df)}."
        )

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    cleaned_df.to_csv(save_active_path, index=False)

    train_df, test_df = split_chronologically(cleaned_df, test_size=test_size)

    available_inputs = [col for col in INPUT_COLUMNS if col in train_df.columns]
    X_train = train_df[available_inputs].copy()
    y_train = train_df[TARGET_COLUMN].astype(float)
    X_test = test_df[available_inputs].copy()
    y_test = test_df[TARGET_COLUMN].astype(float)

    candidates = _build_candidate_models(seed=seed)
    eval_frame = test_df.copy()
    models_meta: Dict[str, Any] = {}

    for model_name, estimator in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("features", MealFeatureEngineer()),
                ("preprocess", build_preprocessor()),
                ("model", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)

        test_preds = np.clip(pipeline.predict(X_test), 0.0, None)
        train_preds = np.clip(pipeline.predict(X_train), 0.0, None)

        test_metrics = calculate_regression_metrics(y_test, test_preds)
        train_metrics = calculate_regression_metrics(y_train, train_preds)

        artifact_filename = MODEL_FILENAMES[model_name]
        artifact_path = MODELS_DIR / artifact_filename
        joblib.dump(pipeline, artifact_path)

        eval_frame[_model_column_name(model_name)] = np.round(test_preds, 2)

        models_meta[model_name] = {
            "artifact_file": artifact_filename,
            "metrics": test_metrics,
            "train_metrics": train_metrics,
            "hyperparameters": {
                k: v for k, v in estimator.get_params().items()
                if k in {"max_depth", "min_samples_leaf", "n_estimators", "random_state", "fit_intercept"}
            },
        }

    # Select best model strictly on out-of-sample RMSE, tie-broken by MAE
    best_model_name = min(
        models_meta.keys(),
        key=lambda name: (
            models_meta[name]["metrics"]["rmse"],
            models_meta[name]["metrics"]["mae"],
        ),
    )

    best_src = MODELS_DIR / models_meta[best_model_name]["artifact_file"]
    shutil.copy2(best_src, BEST_MODEL_PATH)

    eval_frame["best_model_prediction"] = eval_frame[_model_column_name(best_model_name)]
    eval_frame.to_csv(EVALUATION_PREDICTIONS_PATH, index=False)

    is_synthetic = data_source_label.lower() == "synthetic"
    metadata: Dict[str, Any] = {
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "sklearn_version": sklearn.__version__,
        "random_seed": seed,
        "data_source": data_source_label,
        "is_synthetic": is_synthetic,
        "split_method": "Chronological holdout split (no future leakage)",
        "test_size_ratio": test_size,
        "total_records": int(len(cleaned_df)),
        "train_records": int(len(train_df)),
        "test_records": int(len(test_df)),
        "train_date_range": {
            "start": str(train_df["date"].min()),
            "end": str(train_df["date"].max()),
        },
        "test_date_range": {
            "start": str(test_df["date"].min()),
            "end": str(test_df["date"].max()),
        },
        "input_columns": available_inputs,
        "target_column": TARGET_COLUMN,
        "best_model_name": best_model_name,
        "selection_criterion": "Lowest holdout test RMSE (tie-broken by MAE)",
        "models": models_meta,
        "assumptions": GENERATION_ASSUMPTIONS if is_synthetic else {
            "note": "Trained on user-provided dataset. Verify data provenance and measurement accuracy before operational use."
        },
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    summary = {
        "data_source": data_source_label,
        "is_synthetic": is_synthetic,
        "total_records": int(len(cleaned_df)),
        "date_start": str(cleaned_df["date"].min()),
        "date_end": str(cleaned_df["date"].max()),
        "mean_demand": round(float(cleaned_df[TARGET_COLUMN].mean()), 2),
        "std_demand": round(float(cleaned_df[TARGET_COLUMN].std()), 2),
        "min_demand": int(cleaned_df[TARGET_COLUMN].min()),
        "max_demand": int(cleaned_df[TARGET_COLUMN].max()),
        "best_model_name": best_model_name,
    }
    with open(DATASET_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return metadata
