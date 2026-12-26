"""Generate concise, transparent planning recommendations grounded in model outputs."""

from __future__ import annotations

from typing import Dict, Any, List


def build_meal_recommendation(prediction: Dict[str, Any]) -> Dict[str, Any]:
    """Explain the predicted demand and suggested preparation quantity clearly."""
    inputs = prediction.get("normalized_input", {})
    predicted = prediction.get("predicted_portions", 0)
    suggested = prediction.get("suggested_preparation", 0)
    margin_pct = prediction.get("safety_margin_pct", 5.0)
    buffer_qty = max(suggested - predicted, 0)
    capture_pct = prediction.get("attendance_capture_pct", 0.0)
    mae = prediction.get("model_mae")
    meal_type = inputs.get("meal_type", "meal")
    day_of_week = inputs.get("day_of_week", "selected day")
    category = inputs.get("meal_category", "Standard")
    popularity = inputs.get("popularity_tier", "Medium")
    attendance = inputs.get("expected_attendance", 0)

    factors: List[str] = [
        f"Expected attendance is {attendance} students, with an estimated turnout ratio of {capture_pct:.1f}% for {meal_type.lower()}."
    ]

    if category == "Special" or popularity == "High":
        factors.append(
            f"This menu is tagged as {category} ({popularity} popularity), which historically raises demand relative to routine dishes."
        )
    elif popularity == "Low":
        factors.append(
            "This menu carries a lower popularity tier, so preparing well above the forecast increases surplus risk."
        )

    if int(inputs.get("is_weekend", 0)) == 1:
        factors.append(
            f"{day_of_week} falls on a weekend, when hostel meal participation is typically lower than weekdays."
        )

    if int(inputs.get("is_exam_period", 0)) == 1:
        factors.append(
            "Exam period is active, which tends to keep more students dining inside the hostel."
        )

    if int(inputs.get("special_event", 0)) == 1:
        factors.append(
            "A special campus event is active; plan closer to the upper side of the safety buffer for dinner service."
        )

    if str(inputs.get("weather_condition", "Clear")) == "Rainy":
        factors.append(
            "Rainy conditions typically encourage slightly higher on-site dining participation."
        )

    summary = (
        f"Prepare approximately {suggested} portions for {day_of_week} {meal_type.lower()}. "
        f"This reflects the model forecast of {predicted} portions plus a {margin_pct:.1f}% "
        f"safety buffer ({buffer_qty} extra portions)."
    )

    uncertainty_note = None
    if mae is not None:
        uncertainty_note = (
            f"On the chronological test split, {prediction.get('model_name')} recorded an MAE of "
            f"{mae:.2f} portions. Treat the forecast as a planning guide with roughly plus or minus "
            f"{int(round(mae))} portions of typical error."
        )

    return {
        "summary": summary,
        "factors": factors,
        "uncertainty_note": uncertainty_note,
    }


def build_overview_recommendation(
    tomorrow_prediction: Dict[str, Any],
    waste_summary: Dict[str, Any],
) -> str:
    """Create a concise one-paragraph operational note for the Overview screen."""
    prep = tomorrow_prediction.get("suggested_preparation", 0)
    pred = tomorrow_prediction.get("predicted_portions", 0)
    meal_type = tomorrow_prediction.get("normalized_input", {}).get("meal_type", "Dinner")
    day_name = tomorrow_prediction.get("normalized_input", {}).get("day_of_week", "tomorrow")

    base = (
        f"For {day_name} {meal_type.lower()}, the selected model forecasts {pred} portions "
        f"and suggests preparing {prep} portions using the current safety buffer."
    )

    if waste_summary.get("has_baseline"):
        red_pct = waste_summary.get("potential_surplus_reduction_pct", 0.0)
        eff = waste_summary.get("model_efficiency_pct", 0.0)
        return (
            f"{base} Across the holdout period, model-informed preparation achieved "
            f"{eff:.1f}% estimated preparation efficiency and reduced estimated surplus by "
            f"{red_pct:.1f}% compared with the baseline preparation rule."
        )
    return base
