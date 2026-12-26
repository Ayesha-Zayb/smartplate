
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocessing import prepare_data


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
MODEL_FILE = MODEL_DIR / "smartplate_model.joblib"
COMPARISON_FILE = MODEL_DIR / "model_comparison.csv"


def calculate_metrics(actual, predicted):
    return {
        "MAE": round(mean_absolute_error(actual, predicted), 3),
        "RMSE": round(mean_squared_error(actual, predicted) ** 0.5, 3),
        "R2": round(r2_score(actual, predicted), 4)
    }


def train_models():
    print("\n" + "=" * 55)
    print("             SMARTPLATE | MODEL TRAINING")
    print("=" * 55)

    (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
        feature_columns
    ) = prepare_data()

    print(f"\nTraining records:   {len(X_train)}")
    print(f"Validation records: {len(X_validation)}")
    print(f"Testing records:    {len(X_test)}")

    models = {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    }

    comparison = []
    trained_models = {}

    print("\nComparing models on validation data...")
    print("-" * 55)

    for name, model in models.items():
        model.fit(X_train, y_train)

        predictions = model.predict(X_validation)
        metrics = calculate_metrics(y_validation, predictions)

        comparison.append({
            "Model": name,
            "Validation_MAE": metrics["MAE"],
            "Validation_RMSE": metrics["RMSE"],
            "Validation_R2": metrics["R2"]
        })

        trained_models[name] = model

        print(
            f"{name:20} | "
            f"MAE: {metrics['MAE']:8.3f} | "
            f"RMSE: {metrics['RMSE']:8.3f} | "
            f"R2: {metrics['R2']:7.4f}"
        )

    comparison_df = pd.DataFrame(comparison)
    comparison_df = comparison_df.sort_values(
        "Validation_RMSE"
    ).reset_index(drop=True)

    best_name = comparison_df.iloc[0]["Model"]
    best_model = trained_models[best_name]

    print("\n" + "-" * 55)
    print(f"Selected model: {best_name}")

    # Refit the selected model using training + validation data.
    X_train_validation = pd.concat(
        [X_train, X_validation],
        axis=0
    )

    y_train_validation = pd.concat(
        [y_train, y_validation],
        axis=0
    )

    best_model.fit(X_train_validation, y_train_validation)

    # Evaluate once on the untouched test data.
    test_predictions = best_model.predict(X_test)
    test_metrics = calculate_metrics(y_test, test_predictions)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    comparison_df.to_csv(COMPARISON_FILE, index=False)

    model_package = {
        "model": best_model,
        "model_name": best_name,
        "feature_columns": feature_columns,
        "test_metrics": test_metrics,
        "data_source": "Synthetic university cafeteria demand dataset",
        "target": "meals_served"
    }

    joblib.dump(model_package, MODEL_FILE)

    print("\nFINAL TEST RESULTS")
    print("-" * 55)
    print(f"Selected model: {best_name}")
    print(f"MAE:  {test_metrics['MAE']}")
    print(f"RMSE: {test_metrics['RMSE']}")
    print(f"R2:   {test_metrics['R2']}")

    print("\nFiles saved successfully:")
    print(f"Model:      {MODEL_FILE}")
    print(f"Comparison: {COMPARISON_FILE}")

    print("\nNote: Results are based on synthetic data.")
    print("=" * 55)


if __name__ == "__main__":
    train_models()
