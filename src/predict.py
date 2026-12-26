
from pathlib import Path

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_FILE = BASE_DIR / "models" / "smartplate_model.joblib"


def load_model_package():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            "Trained model not found. Run: python src/train.py"
        )

    return joblib.load(MODEL_FILE)


def predict_demand(
    day_of_week,
    meal_type,
    menu_item_count,
    expected_attendance
):
    package = load_model_package()

    model = package["model"]
    feature_columns = package["feature_columns"]

    input_data = pd.DataFrame([{
        "day_of_week": day_of_week,
        "meal_type": meal_type,
        "menu_item_count": int(menu_item_count),
        "expected_attendance": int(expected_attendance)
    }])

    encoded_data = pd.get_dummies(
        input_data,
        columns=["day_of_week", "meal_type"],
        dtype=int
    )

    encoded_data = encoded_data.reindex(
        columns=feature_columns,
        fill_value=0
    )

    prediction = float(model.predict(encoded_data)[0])
    predicted_meals = max(0, round(prediction))

    return {
        "predicted_meals": predicted_meals,
        "model_name": package["model_name"],
        "test_metrics": package["test_metrics"],
        "data_source": package["data_source"]
    }


if __name__ == "__main__":
    result = predict_demand(
        day_of_week="Monday",
        meal_type="Lunch",
        menu_item_count=2,
        expected_attendance=250
    )

    print("\nSMARTPLATE | DEMAND PREDICTION")
    print("-" * 45)
    print(f"Predicted meals required: {result['predicted_meals']}")
    print(f"Selected model: {result['model_name']}")
    print(f"Test R2: {result['test_metrics']['R2']}")
    print(f"Data source: {result['data_source']}")
