"""Central configuration, file paths, schema definitions, and defaults for SmartPlate."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
STYLES_PATH = ASSETS_DIR / "styles.css"

HOSTEL_MENU_PATH = RAW_DATA_DIR / "hostel_menu.csv"
SYNTHETIC_DATA_PATH = RAW_DATA_DIR / "synthetic_meal_demand.csv"
ACTIVE_DATA_PATH = PROCESSED_DATA_DIR / "active_dataset.csv"
DATASET_SUMMARY_PATH = PROCESSED_DATA_DIR / "dataset_summary.json"

METADATA_PATH = MODELS_DIR / "model_metadata.json"
EVALUATION_PREDICTIONS_PATH = MODELS_DIR / "evaluation_predictions.csv"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"

MODEL_FILENAMES = {
    "Linear Regression": "linear_regression.joblib",
    "Decision Tree Regressor": "decision_tree.joblib",
    "Random Forest Regressor": "random_forest.joblib",
}

TARGET_COLUMN = "actual_demand"

REQUIRED_COLUMNS = [
    "date",
    "meal_type",
    "menu_items",
    "meal_category",
    "expected_attendance",
    "actual_demand",
]

MEAL_TYPES = ["Breakfast", "Lunch", "Dinner"]
MEAL_CATEGORIES = ["Vegetarian", "Standard", "Protein", "Special"]
POPULARITY_TIERS = ["Low", "Medium", "High"]
WEATHER_CONDITIONS = ["Clear", "Cloudy", "Rainy", "Hot"]
WEEKDAYS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

DEFAULT_SAFETY_MARGIN_PCT = 5.0
DEFAULT_TEST_SIZE = 0.20
RANDOM_SEED = 42
DEFAULT_HOSTEL_CAPACITY = 260

# Visual identity tokens mirrored in assets/styles.css for Plotly consistency
PALETTE = {
    "background": "#F7F6F0",
    "surface": "#FFFFFF",
    "forest": "#244C3A",
    "forest_soft": "#3D6A56",
    "sage": "#A8B8A0",
    "sage_light": "#DCE4D8",
    "terracotta": "#C47D62",
    "terracotta_light": "#EFE0D9",
    "text": "#292D29",
    "text_muted": "#777A70",
    "border": "#E9E7DE",
}

COLUMN_DESCRIPTIONS = {
    "date": "Calendar date of the meal service (YYYY-MM-DD).",
    "day_of_week": "Weekday name derived from the meal date.",
    "meal_type": "Service period: Breakfast, Lunch, or Dinner.",
    "menu_items": "Primary dishes listed on the hostel mess menu.",
    "meal_category": "Broad dish grouping: Vegetarian, Standard, Protein, or Special.",
    "popularity_tier": "Estimated menu appeal tier (Low, Medium, or High).",
    "expected_attendance": "Estimated number of students present at the hostel.",
    "weather_condition": "Observed or assumed weather condition during service.",
    "temperature_c": "Ambient temperature in degrees Celsius.",
    "is_weekend": "Binary indicator (1 for Saturday/Sunday, 0 otherwise).",
    "is_exam_period": "Binary indicator (1 during university exams, 0 otherwise).",
    "special_event": "Binary indicator (1 for campus/hostel events, 0 otherwise).",
    "actual_demand": "Prediction target: total meal portions demanded/served.",
    "prepared_quantity": "Baseline portions prepared by kitchen (optional operational column).",
    "measured_leftover": "Physically measured leftover portions (available in real observations only).",
    "data_source": "Origin tag identifying whether the record is synthetic or user_provided.",
}
