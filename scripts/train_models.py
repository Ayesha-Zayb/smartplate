"""CLI script to generate the synthetic demo dataset and train all SmartPlate models.

Usage:
    python scripts/train_models.py
    python scripts/train_models.py --regenerate-data
    python scripts/train_models.py --data-path path/to/real_data.csv --source user_provided
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.config import DEFAULT_TEST_SIZE, RANDOM_SEED, SYNTHETIC_DATA_PATH
from src.synthetic_data import generate_synthetic_dataset
from src.train import train_and_persist_models


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SmartPlate demand forecasting models.")
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Optional path to a CSV dataset following the SmartPlate schema.",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="user_provided",
        help="Data source label when using --data-path (default: user_provided).",
    )
    parser.add_argument(
        "--regenerate-data",
        action="store_true",
        help="Regenerate data/raw/synthetic_meal_demand.csv before training.",
    )
    parser.add_argument(
        "--num-days",
        type=int,
        default=180,
        help="Number of days to generate for the synthetic demonstration dataset.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=DEFAULT_TEST_SIZE,
        help="Fraction of chronological dates reserved for testing (default: 0.20).",
    )
    args = parser.parse_args()

    if args.data_path:
        data_file = Path(args.data_path)
        if not data_file.exists():
            raise FileNotFoundError(f"Input dataset not found: {data_file}")
        df = pd.read_csv(data_file)
        source_label = args.source
        print(f"Loaded dataset from {data_file} ({len(df)} rows, source='{source_label}').")
    else:
        if args.regenerate_data or not SYNTHETIC_DATA_PATH.exists():
            df = generate_synthetic_dataset(num_days=args.num_days, seed=RANDOM_SEED)
            print(
                f"Generated synthetic demonstration dataset at {SYNTHETIC_DATA_PATH} "
                f"({len(df)} rows, {args.num_days} days, seed={RANDOM_SEED})."
            )
        else:
            df = pd.read_csv(SYNTHETIC_DATA_PATH)
            print(
                f"Loaded existing synthetic dataset from {SYNTHETIC_DATA_PATH} ({len(df)} rows)."
            )
        source_label = "synthetic"

    metadata = train_and_persist_models(
        df=df,
        data_source_label=source_label,
        test_size=args.test_size,
        seed=RANDOM_SEED,
    )

    print("\nTraining Summary")
    print("-" * 60)
    print(f"Data source : {metadata['data_source']} (synthetic={metadata['is_synthetic']})")
    print(
        f"Split       : {metadata['train_records']} train "
        f"({metadata['train_date_range']['start']} to {metadata['train_date_range']['end']}) | "
        f"{metadata['test_records']} test "
        f"({metadata['test_date_range']['start']} to {metadata['test_date_range']['end']})"
    )
    print("\nHoldout Test Metrics:")
    for model_name, info in metadata["models"].items():
        m = info["metrics"]
        marker = "  [SELECTED]" if model_name == metadata["best_model_name"] else ""
        print(
            f"  {model_name:<25} MAE={m['mae']:<6.2f} RMSE={m['rmse']:<6.2f} R2={m['r2']:<7.4f}{marker}"
        )
    print(f"\nBest model saved to models/best_model.joblib: {metadata['best_model_name']}")


if __name__ == "__main__":
    main()
