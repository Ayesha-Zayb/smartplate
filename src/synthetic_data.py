"""Reproducible synthetic meal demand generator anchored to the hostel menu template.

IMPORTANT: This module exists strictly because historical hostel meal sales,
student attendance logs, and measured leftovers are not yet available.
All generated records are tagged with data_source = 'synthetic' and rely on
explicit, configurable assumptions documented in GENERATION_ASSUMPTIONS.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_HOSTEL_CAPACITY,
    HOSTEL_MENU_PATH,
    RANDOM_SEED,
    SYNTHETIC_DATA_PATH,
)

GENERATION_ASSUMPTIONS: Dict[str, Any] = {
    "random_seed": RANDOM_SEED,
    "num_days": 180,
    "base_hostel_capacity": DEFAULT_HOSTEL_CAPACITY,
    "meals_per_day": ["Breakfast", "Lunch", "Dinner"],
    "meal_attendance_rates": {
        "Breakfast": 0.68,
        "Lunch": 0.78,
        "Dinner": 0.84,
    },
    "category_multipliers": {
        "Vegetarian": 0.94,
        "Standard": 1.00,
        "Protein": 1.04,
        "Special": 1.12,
    },
    "popularity_multipliers": {
        "Low": 0.93,
        "Medium": 1.00,
        "High": 1.07,
    },
    "weather_multipliers": {
        "Clear": 1.00,
        "Cloudy": 1.01,
        "Rainy": 1.05,
        "Hot": 0.96,
    },
    "weekend_attendance_factor": 0.78,
    "exam_period_demand_factor": 1.06,
    "special_event_bonus_portions": 22,
    "random_noise_std_portions": 6.5,
    "naive_kitchen_buffer_pct": 14.0,
    "note": (
        "Synthetic demonstration dataset modeled on a 260-student university hostel. "
        "It does not represent real cafeteria observations or measured food waste."
    ),
}


def generate_synthetic_dataset(
    menu_path: Path = HOSTEL_MENU_PATH,
    output_path: Path = SYNTHETIC_DATA_PATH,
    num_days: int = 180,
    end_date: date | None = None,
    seed: int = RANDOM_SEED,
    base_capacity: int = DEFAULT_HOSTEL_CAPACITY,
) -> pd.DataFrame:
    """Generate a reproducible synthetic meal demand dataset aligned with the hostel menu."""
    if not menu_path.exists():
        raise FileNotFoundError(
            f"Hostel menu template not found at {menu_path}. "
            "Ensure data/raw/hostel_menu.csv exists before generating data."
        )

    menu_df = pd.read_csv(menu_path)
    required_menu_cols = {
        "day_of_week",
        "meal_type",
        "menu_items",
        "meal_category",
        "popularity_tier",
    }
    missing = required_menu_cols - set(menu_df.columns)
    if missing:
        raise ValueError(f"Menu template is missing columns: {sorted(missing)}")

    rng = np.random.default_rng(seed)
    if end_date is None:
        end_date = date(2026, 12, 24)
    start_date = end_date - timedelta(days=num_days - 1)

    menu_lookup = {
        (row["day_of_week"], row["meal_type"]): row
        for _, row in menu_df.iterrows()
    }

    meal_rates = GENERATION_ASSUMPTIONS["meal_attendance_rates"]
    cat_mults = GENERATION_ASSUMPTIONS["category_multipliers"]
    pop_mults = GENERATION_ASSUMPTIONS["popularity_multipliers"]
    weather_mults = GENERATION_ASSUMPTIONS["weather_multipliers"]
    naive_buffer = 1.0 + GENERATION_ASSUMPTIONS["naive_kitchen_buffer_pct"] / 100.0

    # Define deterministic recurring exam windows (14 days near mid-term and final)
    exam_day_indices = set(range(50, 64)) | set(range(140, 154))

    # Deterministic campus event days (roughly 6% of days)
    event_day_indices = {
        int(i) for i in rng.choice(num_days, size=max(4, num_days // 18), replace=False)
    }

    rows = []
    for day_idx in range(num_days):
        current_date = start_date + timedelta(days=day_idx)
        weekday = current_date.strftime("%A")
        is_weekend = 1 if current_date.weekday() >= 5 else 0
        is_exam = 1 if day_idx in exam_day_indices else 0
        special_event = 1 if day_idx in event_day_indices else 0

        # Seasonal ambient temperature curve (cool autumn/winter to warmer summer)
        seasonal_temp = 23.0 + 9.0 * np.sin((current_date.timetuple().tm_yday - 105) * 2 * np.pi / 365.0)
        temperature_c = round(float(seasonal_temp + rng.normal(0.0, 2.5)), 1)

        if temperature_c >= 31.0:
            weather = rng.choice(["Hot", "Clear"], p=[0.65, 0.35])
        elif rng.random() < 0.14:
            weather = "Rainy"
        elif rng.random() < 0.35:
            weather = "Cloudy"
        else:
            weather = "Clear"

        # Daily expected hostel attendance fluctuates slightly around capacity
        weekend_factor = GENERATION_ASSUMPTIONS["weekend_attendance_factor"] if is_weekend else 1.0
        exam_attendance_boost = 1.05 if is_exam else 1.0
        # Mild semester-wide upward trend reflecting hostel occupancy settling in
        occupancy_trend = 0.94 + 0.08 * (day_idx / max(num_days - 1, 1))
        daily_attendance = int(
            np.clip(
                round(base_capacity * weekend_factor * exam_attendance_boost * occupancy_trend + rng.normal(0, 10)),
                int(base_capacity * 0.55),
                base_capacity,
            )
        )

        for meal_type in GENERATION_ASSUMPTIONS["meals_per_day"]:
            menu_row = menu_lookup.get((weekday, meal_type))
            if menu_row is None:
                continue

            menu_items = str(menu_row["menu_items"])
            category = str(menu_row["meal_category"])
            popularity = str(menu_row["popularity_tier"])

            base_rate = meal_rates[meal_type]
            cat_mult = cat_mults.get(category, 1.0)
            pop_mult = pop_mults.get(popularity, 1.0)
            weather_mult = weather_mults.get(weather, 1.0)

            # Students slightly prefer hot lunch/dinner when rainy, fewer cold breakfasts on weekends
            meal_weather_adj = 1.0
            if weather == "Rainy" and meal_type in ("Lunch", "Dinner"):
                meal_weather_adj = 1.02
            if is_weekend and meal_type == "Breakfast":
                meal_weather_adj *= 0.93
            if weekday == "Friday" and meal_type == "Lunch":
                # Higher turnout for Friday Biryani lunch
                meal_weather_adj *= 1.05

            exam_mult = GENERATION_ASSUMPTIONS["exam_period_demand_factor"] if is_exam else 1.0
            event_bonus = (
                GENERATION_ASSUMPTIONS["special_event_bonus_portions"]
                if (special_event and meal_type == "Dinner")
                else 0.0
            )

            expected_raw = (
                daily_attendance
                * base_rate
                * cat_mult
                * pop_mult
                * weather_mult
                * meal_weather_adj
                * exam_mult
                + event_bonus
            )
            noise = rng.normal(0.0, GENERATION_ASSUMPTIONS["random_noise_std_portions"])
            actual_demand = int(np.clip(round(expected_raw + noise), 35, int(base_capacity * 1.15)))

            # Illustrative baseline kitchen rule (flat attendance rate + fixed over-prep buffer)
            # Used purely to compare against ML-assisted preparation in Waste Insights.
            naive_prepared = int(round(daily_attendance * base_rate * naive_buffer))

            rows.append(
                {
                    "date": current_date.isoformat(),
                    "day_of_week": weekday,
                    "meal_type": meal_type,
                    "menu_items": menu_items,
                    "meal_category": category,
                    "popularity_tier": popularity,
                    "expected_attendance": daily_attendance,
                    "weather_condition": str(weather),
                    "temperature_c": temperature_c,
                    "is_weekend": is_weekend,
                    "is_exam_period": is_exam,
                    "special_event": special_event,
                    "prepared_quantity": naive_prepared,
                    "actual_demand": actual_demand,
                    "data_source": "synthetic",
                }
            )

    df = pd.DataFrame(rows).sort_values(["date", "meal_type"]).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df
