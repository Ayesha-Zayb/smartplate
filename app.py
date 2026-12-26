
from flask import Flask, render_template, request, jsonify
from pathlib import Path
from datetime import datetime
import sys
import pandas as pd
import numpy as np

# --------------------------------------------------
# APPLICATION SETUP
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

from predict import predict_demand

app = Flask(__name__)

DATA_FILE = BASE_DIR / "data" / "synthetic_demand.csv"
ACTUAL_FILE = BASE_DIR / "data" / "actual_records.csv"
MODEL_FILE = BASE_DIR / "models" / "model_comparison.csv"

DAYS = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday"
]

MEALS = ["Breakfast", "Lunch", "Dinner"]

COLUMNS = [
    "date",
    "day_of_week",
    "meal_type",
    "menu_items",
    "menu_item_count",
    "expected_attendance",
    "meals_prepared",
    "meals_served",
    "food_leftover"
]


# --------------------------------------------------
# DATA HELPERS
# --------------------------------------------------

def empty_dataset():
    return pd.DataFrame(columns=COLUMNS)


def load_csv_safely(path):
    if not path.exists():
        return empty_dataset()

    try:
        df = pd.read_csv(path)

        for column in COLUMNS:
            if column not in df.columns:
                df[column] = None

        df = df[COLUMNS].copy()

        df["date"] = pd.to_datetime(df["date"], errors="coerce")

        numeric_columns = [
            "menu_item_count",
            "expected_attendance",
            "meals_prepared",
            "meals_served",
            "food_leftover"
        ]

        for column in numeric_columns:
            df[column] = pd.to_numeric(
                df[column], errors="coerce"
            )

        df = df.dropna(
            subset=["date", "day_of_week", "meal_type"]
        )

        df["day_of_week"] = df["day_of_week"].astype(str)
        df["meal_type"] = df["meal_type"].astype(str)

        return df

    except Exception as error:
        print(f"Could not read {path}: {error}")
        return empty_dataset()


def load_combined_data():
    synthetic = load_csv_safely(DATA_FILE)
    actual = load_csv_safely(ACTUAL_FILE)

    synthetic["record_source"] = "Synthetic"
    actual["record_source"] = "Actual"

    return pd.concat(
        [synthetic, actual],
        ignore_index=True
    )


def safe_number(value, default=0):
    try:
        result = float(value)

        if not np.isfinite(result):
            return default

        return result

    except (TypeError, ValueError):
        return default


def rounded(value, decimals=2):
    return round(safe_number(value), decimals)


def get_model_information():
    try:
        result = predict_demand(
            day_of_week="Monday",
            meal_type="Lunch",
            menu_item_count=2,
            expected_attendance=200
        )

        return {
            "model": result.get("model_name", "Regression model"),
            "metrics": result.get("test_metrics", {}),
            "data_source": result.get(
                "data_source",
                "Synthetic university cafeteria demand dataset"
            )
        }

    except Exception as error:
        print(f"Model information error: {error}")

        return {
            "model": "Unavailable",
            "metrics": {},
            "data_source": "Synthetic dataset"
        }


def get_model_comparison():
    if not MODEL_FILE.exists():
        return []

    try:
        df = pd.read_csv(MODEL_FILE)
        df = df.replace({np.nan: None})
        return df.to_dict(orient="records")

    except Exception as error:
        print(f"Model comparison error: {error}")
        return []


# --------------------------------------------------
# MAIN DASHBOARD
# --------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


# --------------------------------------------------
# OVERVIEW API
# --------------------------------------------------

@app.route("/api/overview")
def overview():
    model_info = get_model_information()

    synthetic = load_csv_safely(DATA_FILE)
    actual = load_csv_safely(ACTUAL_FILE)

    return jsonify({
        "status": "success",
        "model": model_info["model"],
        "metrics": model_info["metrics"],
        "dataset": {
            "name": "SmartPlate Synthetic Dataset",
            "description": "Synthetic university cafeteria demand records.",
            "records": len(synthetic)
        },
        "actual_records": len(actual),
        "data_source": model_info["data_source"]
    })


# --------------------------------------------------
# DEMAND PREDICTION API
# --------------------------------------------------

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True) or {}

        day = str(data.get("day_of_week", "")).strip()
        meal = str(data.get("meal_type", "")).strip()

        if day not in DAYS:
            return jsonify({"error": "Please select a valid day."}), 400

        if meal not in MEALS:
            return jsonify({"error": "Please select a valid meal service."}), 400

        menu_count = int(data.get("menu_item_count", 0))
        attendance = int(data.get("expected_attendance", 0))
        prepared = int(data.get("meals_prepared", 0))

        if not 1 <= menu_count <= 30:
            return jsonify({"error": "Select between 1 and 30 menu items."}), 400

        if not 1 <= attendance <= 10000:
            return jsonify({"error": "Attendance must be between 1 and 10,000."}), 400

        if not 0 <= prepared <= 10000:
            return jsonify({"error": "Prepared meals must be between 0 and 10,000."}), 400

        result = predict_demand(
            day_of_week=day,
            meal_type=meal,
            menu_item_count=menu_count,
            expected_attendance=attendance
        )

        predicted = max(
            0,
            int(round(safe_number(result.get("predicted_meals", 0))))
        )

        surplus = max(0, prepared - predicted)
        shortage = max(0, predicted - prepared)

        if surplus:
            insight = (
                f"Your preparation plan may exceed estimated demand "
                f"by {surplus} meals. Consider reducing preparation."
            )
        elif shortage:
            insight = (
                f"Your preparation plan may fall short by "
                f"{shortage} meals. Consider preparing more."
            )
        else:
            insight = "Your preparation quantity matches the estimated demand."

        return jsonify({
            "status": "success",
            "predicted_meals": predicted,
            "meals_prepared": prepared,
            "surplus": surplus,
            "shortage": shortage,
            "insight": insight,
            "model": result.get("model_name", "Regression model"),
            "metrics": result.get("test_metrics", {}),
            "data_source": result.get("data_source", "Synthetic dataset"),
            "meal_type": meal,
            "day_of_week": day
        })

    except (TypeError, ValueError):
        return jsonify({
            "error": "Please enter valid numerical values."
        }), 400

    except Exception as error:
        print(f"Prediction error: {error}")

        return jsonify({
            "error": "The forecast could not be generated. Check that the trained model exists."
        }), 500


# --------------------------------------------------
# SAVE ACTUAL CAFETERIA RECORDS
# --------------------------------------------------

@app.route("/api/records", methods=["POST"])
def save_record():
    try:
        data = request.get_json(silent=True) or {}

        date_value = str(data.get("date", "")).strip()
        day = str(data.get("day_of_week", "")).strip()
        meal = str(data.get("meal_type", "")).strip()

        try:
            parsed_date = datetime.strptime(
                date_value, "%Y-%m-%d"
            )
        except ValueError:
            return jsonify({"error": "Please provide a valid service date."}), 400

        if day not in DAYS:
            return jsonify({"error": "Invalid day of the week."}), 400

        if meal not in MEALS:
            return jsonify({"error": "Invalid meal service."}), 400

        attendance = int(data.get("expected_attendance", -1))
        prepared = int(data.get("meals_prepared", -1))
        served = int(data.get("meals_served", -1))
        leftover = int(data.get("food_leftover", -1))
        menu_count = int(data.get("menu_item_count", 0))

        values = [attendance, prepared, served, leftover]

        if any(value < 0 or value > 10000 for value in values):
            return jsonify({
                "error": "Meal quantities must be between 0 and 10,000."
            }), 400

        if menu_count < 1 or menu_count > 30:
            return jsonify({"error": "Menu item count must be between 1 and 30."}), 400

        if served + leftover > prepared:
            return jsonify({
                "error": "Meals served plus leftovers cannot exceed meals prepared."
            }), 400

        menu_items = str(
            data.get("menu_items", "Not specified")
        ).strip()

        record = pd.DataFrame([{
            "date": parsed_date.strftime("%Y-%m-%d"),
            "day_of_week": day,
            "meal_type": meal,
            "menu_items": menu_items,
            "menu_item_count": menu_count,
            "expected_attendance": attendance,
            "meals_prepared": prepared,
            "meals_served": served,
            "food_leftover": leftover
        }])

        ACTUAL_FILE.parent.mkdir(parents=True, exist_ok=True)

        write_header = not ACTUAL_FILE.exists()

        record.to_csv(
            ACTUAL_FILE,
            mode="a",
            header=write_header,
            index=False
        )

        return jsonify({
            "status": "success",
            "message": "Actual cafeteria record saved successfully."
        })

    except (TypeError, ValueError):
        return jsonify({
            "error": "Please enter valid numbers for all meal quantities."
        }), 400

    except Exception as error:
        print(f"Record saving error: {error}")

        return jsonify({
            "error": "The cafeteria record could not be saved."
        }), 500


# --------------------------------------------------
# ANALYTICS API
# --------------------------------------------------

@app.route("/api/analytics")
def analytics():
    try:
        df = load_combined_data()

        start_date = request.args.get("start_date", "").strip()
        end_date = request.args.get("end_date", "").strip()
        meal_filter = request.args.get("meal_type", "All")
        day_filter = request.args.get("day_of_week", "All")
        source_filter = request.args.get("source", "All")

        if start_date:
            start = pd.to_datetime(start_date, errors="coerce")

            if pd.isna(start):
                return jsonify({"error": "Invalid start date."}), 400

            df = df[df["date"] >= start]

        if end_date:
            end = pd.to_datetime(end_date, errors="coerce")

            if pd.isna(end):
                return jsonify({"error": "Invalid end date."}), 400

            df = df[df["date"] <= end]

        if meal_filter != "All":
            if meal_filter not in MEALS:
                return jsonify({"error": "Invalid meal filter."}), 400

            df = df[df["meal_type"] == meal_filter]

        if day_filter != "All":
            if day_filter not in DAYS:
                return jsonify({"error": "Invalid weekday filter."}), 400

            df = df[df["day_of_week"] == day_filter]

        if source_filter != "All":
            if source_filter not in ["Synthetic", "Actual"]:
                return jsonify({"error": "Invalid source filter."}), 400

            df = df[df["record_source"] == source_filter]

        total_records = len(df)

        daily = {}
        meal_breakdown = {}

        if total_records:
            daily_series = (
                df.groupby("day_of_week")["expected_attendance"]
                .mean()
                .reindex(DAYS)
            )

            daily = {
                day: rounded(value)
                for day, value in daily_series.dropna().items()
            }

            meal_series = (
                df.groupby("meal_type")["meals_served"]
                .mean()
                .reindex(MEALS)
            )

            meal_breakdown = {
                meal: rounded(value)
                for meal, value in meal_series.dropna().items()
            }

        total_served = int(df["meals_served"].fillna(0).sum())
        total_leftover = int(df["food_leftover"].fillna(0).sum())

        average_attendance = (
            rounded(df["expected_attendance"].mean())
            if total_records else 0
        )

        average_leftover = (
            rounded(df["food_leftover"].mean())
            if total_records else 0
        )

        average_served = (
            rounded(df["meals_served"].mean())
            if total_records else 0
        )

        source_counts = df["record_source"].value_counts()

        synthetic_count = int(source_counts.get("Synthetic", 0))
        actual_count = int(source_counts.get("Actual", 0))

        date_range = {
            "start": None,
            "end": None
        }

        if total_records:
            date_range = {
                "start": df["date"].min().strftime("%Y-%m-%d"),
                "end": df["date"].max().strftime("%Y-%m-%d")
            }

        return jsonify({
            "status": "success",
            "total_records": total_records,
            "total_served": total_served,
            "total_leftover": total_leftover,
            "average_attendance": average_attendance,
            "average_leftover": average_leftover,
            "average_served": average_served,
            "daily": daily,
            "meal_breakdown": meal_breakdown,
            "source_breakdown": {
                "Synthetic": synthetic_count,
                "Actual": actual_count
            },
            "synthetic_records": synthetic_count,
            "actual_records": actual_count,
            "date_range": date_range,
            "filters": {
                "start_date": start_date,
                "end_date": end_date,
                "meal_type": meal_filter,
                "day_of_week": day_filter,
                "source": source_filter
            },
            "data_source": "Synthetic and actual cafeteria records"
        })

    except Exception as error:
        print(f"Analytics error: {error}")

        return jsonify({
            "error": "Analytics could not be loaded."
        }), 500


# --------------------------------------------------
# MODEL PERFORMANCE API
# --------------------------------------------------

@app.route("/api/model")
def model():
    information = get_model_information()

    return jsonify({
        "status": "success",
        "model": information["model"],
        "metrics": information["metrics"],
        "comparison": get_model_comparison(),
        "data_source": information["data_source"],
        "note": (
            "The selected model's test metrics are calculated on held-out "
            "synthetic data. Candidate selection uses validation performance."
        )
    })


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
