
import numpy as np
import pandas as pd
from pathlib import Path

# Reproducible demonstration data
rng = np.random.default_rng(42)

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_FILE = BASE_DIR / "data" / "synthetic_demand.csv"

menus = {
    "Breakfast": [
        "Paratha, Omelette, Chai",
        "Flatbread, Chai",
        "Paratha, Potato Curry, Chai"
    ],
    "Lunch": [
        "Chicken, Boiled Rice, Salad",
        "Spinach, Flatbread",
        "Potato Curry, Flatbread",
        "Mixed Vegetables, Boiled Rice"
    ],
    "Dinner": [
        "Chicken, Flatbread",
        "Spinach, Boiled Rice",
        "Mixed Vegetables, Flatbread",
        "Potato Curry, Boiled Rice"
    ]
}

meal_attendance = {
    "Breakfast": 180,
    "Lunch": 240,
    "Dinner": 220
}

records = []

dates = pd.date_range(
    start="2026-01-01",
    periods=365,
    freq="D"
)

for current_date in dates:

    day = current_date.day_name()

    for meal_type, base_attendance in meal_attendance.items():

        # Simulated attendance variation
        weekend_factor = 0.75 if day in ["Saturday", "Sunday"] else 1.0

        attendance = int(
            base_attendance * weekend_factor
            + rng.normal(0, 12)
        )

        attendance = max(attendance, 20)

        menu = rng.choice(menus[meal_type])

        menu_item_count = len(menu.split(","))

        # Simulated demand assumptions
        meal_factor = {
            "Breakfast": 0.92,
            "Lunch": 0.96,
            "Dinner": 0.94
        }[meal_type]

        demand = int(
            attendance * meal_factor
            + (menu_item_count - 2) * 3
            + rng.normal(0, 7)
        )

        demand = max(0, min(demand, attendance + 15))

        prepared = max(
            0,
            int(attendance * 1.02)
        )

        meals_served = min(demand, prepared)
        leftovers = max(prepared - meals_served, 0)

        records.append({
            "date": current_date.date(),
            "day_of_week": day,
            "meal_type": meal_type,
            "menu_items": menu,
            "menu_item_count": menu_item_count,
            "expected_attendance": attendance,
            "meals_prepared": prepared,
            "meals_served": meals_served,
            "food_leftover": leftovers
        })

df = pd.DataFrame(records)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False)

print("SmartPlate synthetic dataset generated successfully.")
print(f"Total records: {len(df)}")
print(f"Saved to: {OUTPUT_FILE}")
print("\nDataset preview:")
print(df.head())
