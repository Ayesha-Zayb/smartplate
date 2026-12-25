"""Transparent regression evaluation and food preparation formulas."""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_regression_metrics(y_true, y_pred) -> Dict[str, float]:
    """Compute MAE, RMSE, and R-squared for regression predictions."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))
    r2 = float(r2_score(y_true_arr, y_pred_arr)) if len(y_true_arr) > 1 else 0.0

    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
    }


def calculate_suggested_preparation(
    predicted_demand: float, safety_margin_pct: float = 5.0
) -> int:
    """Apply a configurable safety margin percentage to predicted demand.

    Formula:
        Suggested Preparation = ceil(Predicted Demand * (1 + safety_margin_pct / 100))
    """
    safe_demand = max(float(predicted_demand), 0.0)
    margin = max(float(safety_margin_pct), 0.0) / 100.0
    return int(math.ceil(safe_demand * (1.0 + margin)))


def calculate_surplus(prepared_quantity: float, actual_demand: float) -> float:
    """Estimated surplus: max(Prepared Quantity - Actual Demand, 0)."""
    return max(float(prepared_quantity) - float(actual_demand), 0.0)


def calculate_shortage(prepared_quantity: float, actual_demand: float) -> float:
    """Estimated shortage: max(Actual Demand - Prepared Quantity, 0)."""
    return max(float(actual_demand) - float(prepared_quantity), 0.0)


def calculate_preparation_efficiency(
    actual_demand: float, prepared_quantity: float
) -> float:
    """Preparation efficiency percentage: min(Actual, Prepared) / Prepared * 100."""
    prep = float(prepared_quantity)
    if prep <= 0:
        return 0.0
    served = min(max(float(actual_demand), 0.0), prep)
    return round((served / prep) * 100.0, 2)


def compute_waste_comparison(
    eval_df: pd.DataFrame,
    predicted_col: str,
    safety_margin_pct: float = 5.0,
    baseline_col: str = "prepared_quantity",
) -> dict:
    """Compare baseline preparation against model-informed preparation transparently.

    Note: This computes estimated surplus and shortage from the holdout records,
    not physically measured kitchen waste.
    """
    df = eval_df.copy()
    actual = pd.to_numeric(df["actual_demand"], errors="coerce").fillna(0.0)
    predicted = pd.to_numeric(df[predicted_col], errors="coerce").fillna(0.0)
    suggested = predicted.apply(
        lambda v: calculate_suggested_preparation(v, safety_margin_pct)
    )

    model_surplus = np.maximum(suggested - actual, 0.0)
    model_shortage = np.maximum(actual - suggested, 0.0)
    total_actual = float(actual.sum())
    total_suggested = float(suggested.sum())
    total_model_surplus = float(model_surplus.sum())
    total_model_shortage = float(model_shortage.sum())

    model_eff = (
        round((float(np.minimum(actual, suggested).sum()) / total_suggested) * 100.0, 2)
        if total_suggested > 0
        else 0.0
    )

    result = {
        "meal_count": int(len(df)),
        "total_actual_demand": int(round(total_actual)),
        "total_suggested_preparation": int(round(total_suggested)),
        "total_model_surplus": int(round(total_model_surplus)),
        "total_model_shortage": int(round(total_model_shortage)),
        "avg_model_surplus_per_meal": round(float(model_surplus.mean()), 2) if len(df) else 0.0,
        "avg_model_shortage_per_meal": round(float(model_shortage.mean()), 2) if len(df) else 0.0,
        "model_efficiency_pct": model_eff,
        "has_baseline": False,
        "rows": df.assign(
            suggested_preparation=suggested,
            model_surplus=model_surplus,
            model_shortage=model_shortage,
        ),
    }

    if baseline_col in df.columns and df[baseline_col].notna().any():
        baseline = pd.to_numeric(df[baseline_col], errors="coerce").fillna(suggested)
        base_surplus = np.maximum(baseline - actual, 0.0)
        base_shortage = np.maximum(actual - baseline, 0.0)
        total_baseline = float(baseline.sum())
        total_base_surplus = float(base_surplus.sum())
        total_base_shortage = float(base_shortage.sum())
        base_eff = (
            round((float(np.minimum(actual, baseline).sum()) / total_baseline) * 100.0, 2)
            if total_baseline > 0
            else 0.0
        )

        potential_reduction = max(total_base_surplus - total_model_surplus, 0.0)
        reduction_pct = (
            round((potential_reduction / total_base_surplus) * 100.0, 2)
            if total_base_surplus > 0
            else 0.0
        )

        result.update(
            {
                "has_baseline": True,
                "total_baseline_preparation": int(round(total_baseline)),
                "total_baseline_surplus": int(round(total_base_surplus)),
                "total_baseline_shortage": int(round(total_base_shortage)),
                "baseline_efficiency_pct": base_eff,
                "potential_surplus_reduction": int(round(potential_reduction)),
                "potential_surplus_reduction_pct": reduction_pct,
                "rows": result["rows"].assign(
                    baseline_preparation=baseline,
                    baseline_surplus=base_surplus,
                    baseline_shortage=base_shortage,
                ),
            }
        )

    return result
