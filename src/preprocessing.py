
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "synthetic_demand.csv"

FEATURE_COLUMNS = [
    "day_of_week",
    "meal_type",
    "menu_item_count",
    "expected_attendance"
]

TARGET_COLUMN = "meals_served"


def load_dataset():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    required_columns = [
        "date",
        *FEATURE_COLUMNS,
        TARGET_COLUMN,
        "food_leftover"
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Dataset is missing columns: {', '.join(missing)}"
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    numeric_columns = [
        "menu_item_count",
        "expected_attendance",
        TARGET_COLUMN,
        "food_leftover"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=required_columns
    ).copy()

    df = df.sort_values(
        "date"
    ).reset_index(drop=True)

    if len(df) < 30:
        raise ValueError(
            "At least 30 valid records are required."
        )

    return df


def encode_features(df, feature_columns=None):

    X = pd.get_dummies(
        df[FEATURE_COLUMNS].copy(),
        columns=[
            "day_of_week",
            "meal_type"
        ],
        dtype=int
    )

    if feature_columns is not None:

        X = X.reindex(
            columns=feature_columns,
            fill_value=0
        )

    return X


def prepare_data():

    df = load_dataset()

    X = encode_features(df)

    y = df[TARGET_COLUMN].astype(float)

    # Chronological data splitting

    total_records = len(df)

    train_end = int(total_records * 0.70)

    validation_end = int(total_records * 0.85)

    X_train = X.iloc[:train_end]
    X_validation = X.iloc[train_end:validation_end]
    X_test = X.iloc[validation_end:]

    y_train = y.iloc[:train_end]
    y_validation = y.iloc[train_end:validation_end]
    y_test = y.iloc[validation_end:]

    return (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
        list(X.columns)
    )


if __name__ == "__main__":

    parts = prepare_data()

    print("\nSMARTPLATE DATA PREPARATION")
    print("=" * 40)

    print(f"Training records: {len(parts[0])}")
    print(f"Validation records: {len(parts[1])}")
    print(f"Testing records: {len(parts[2])}")

    print(f"Encoded features: {len(parts[6])}")

    print("\nChronological splitting: Enabled")
    print("Dataset preparation successful.")
