# SmartPlate

**Food Demand Forecasting and Waste Reduction System**  
*Better planning. Less waste.*

SmartPlate is a university BS Artificial Intelligence final project built with Python, Streamlit, and scikit-learn. It forecasts daily hostel meal demand using reproducible regression pipelines and helps kitchen planners translate predictions into transparent preparation quantities.

## Objectives

1. Predict expected meal portions (`actual_demand`) from calendar, menu, attendance, and operational context features.
2. Compare three regression algorithms on a leak-free chronological holdout split:
   - Linear Regression
   - Decision Tree Regressor
   - Random Forest Regressor
3. Convert forecasts into suggested preparation quantities using a configurable safety margin and transparent surplus/shortage formulas.
4. Keep data provenance explicit so synthetic demonstration records are never confused with real cafeteria observations.

## Project Structure

```text
smartplate/
├── app.py                        # Streamlit entry point and editorial navigation shell
├── requirements.txt              # Python package dependencies
├── .streamlit/config.toml        # Base theme and disabled default sidebar navigation
├── assets/
│   └── styles.css                # Custom editorial CSS (Playfair Display + Inter)
├── data/
│   ├── raw/
│   │   ├── hostel_menu.csv       # Editable weekly hostel mess menu template
│   │   └── synthetic_meal_demand.csv
│   ├── processed/                # Active dataset and summary exported at training time
│   └── README.md                 # Data schema and provenance notes
├── models/                       # Serialized joblib pipelines, metadata, holdout outputs
├── src/
│   ├── config.py                 # Paths, schema constants, design tokens
│   ├── synthetic_data.py         # Reproducible synthetic demo data generator (seed=42)
│   ├── data_loader.py            # Loading and schema validation for CSV files
│   ├── feature_engineering.py    # Stateless sklearn transformer (no target leakage)
│   ├── preprocessing.py          # Cleaning + ColumnTransformer (impute, scale, encode)
│   ├── metrics.py                # MAE, RMSE, R2, surplus, shortage, efficiency formulas
│   ├── evaluation.py             # Chronological splitting, comparison table, feature weights
│   ├── train.py                  # Training, selection, and joblib persistence
│   ├── predict.py                # Inference wrapper loading saved pipelines
│   └── recommendations.py        # Plain-language notes grounded in model outputs
├── pages/
│   ├── landing.py                # Introductory screen and workspace snapshot
│   ├── overview.py               # Tomorrow forecast and operational summary
│   ├── demand_studio.py          # Interactive single-meal prediction workspace
│   ├── forecast_explorer.py      # Holdout predicted vs actual and demand trends
│   ├── waste_insights.py         # Transparent surplus/shortage trade-off analysis
│   ├── scenario_lab.py           # Side-by-side sensitivity testing
│   ├── model_performance.py      # Three-model benchmark and diagnostic plots
│   ├── data_explorer.py          # Schema inspection, distributions, and CSV retraining
│   └── ui_components.py          # Shared visual helpers and Plotly styling
├── scripts/
│   └── train_models.py           # Reproducible CLI training script
└── tests/
    ├── test_data_validation.py
    ├── test_preprocessing.py
    └── test_predictions.py
```

## Installation

### Windows (One-Click Launcher)

Double-click `run_smartplate.bat` inside the `smartplate` folder. It creates `.venv`, installs dependencies, trains the initial models if missing, and launches SmartPlate in your default browser.

### Windows (PowerShell or Command Prompt)

```powershell
cd smartplate
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### macOS / Linux

```bash
cd smartplate
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Project

1. Generate the synthetic demonstration dataset and train all three models:

```bash
python scripts/train_models.py --regenerate-data
```

2. Launch the Streamlit application:

```bash
streamlit run app.py
```

3. Run the automated test suite:

```bash
pytest -v
```

To train on a real hostel CSV dataset from the command line:

```bash
python scripts/train_models.py --data-path path/to/your_observations.csv --source hostel_observations
```

You can also upload and validate a CSV directly inside the **Data Explorer** section of the application and retrain all three models interactively.

## Methodology and Machine Learning Pipeline

### Preprocessing and Leakage Prevention

- Each candidate model is wrapped inside a single scikit-learn `Pipeline` containing:
  1. `MealFeatureEngineer` (calendar encodings, weekday sin/cos, menu item count, popularity score)
  2. `ColumnTransformer` (median imputation + standard scaling for numeric features; mode imputation + one-hot encoding with `handle_unknown="ignore"` for categorical features)
  3. The regression estimator
- Because inference loads the exact serialized `Pipeline` via `joblib`, preprocessing during prediction matches training identically.
- The train/test split is **chronological** (first 80% of dates for training, final 20% of dates for testing) so future observations never leak into the training set.
- Best-model selection uses the lowest holdout test RMSE, tie-broken by test MAE.

### Evaluation Summary (Synthetic Demonstration Dataset)

Results recorded from `python scripts/train_models.py --regenerate-data` (`540` rows across `180` days, `432` train / `108` chronological holdout test, `seed=42`):

| Model | Holdout MAE | Holdout RMSE | Holdout R2 | Selected |
| --- | ---: | ---: | ---: | --- |
| Linear Regression | 5.97 | 7.55 | 0.9633 | Yes |
| Random Forest Regressor | 6.86 | 8.53 | 0.9531 | No |
| Decision Tree Regressor | 7.77 | 9.80 | 0.9381 | No |

Note: Linear Regression performs best on this synthetic dataset because the underlying demand process combines smooth attendance and seasonal trends that extrapolate linearly into the later chronological test window. Performance on real hostel records may favor a different model.

## Transparent Preparation Formulas

```text
Suggested Preparation = ceil(Predicted Demand * (1 + Safety Margin / 100))
Estimated Surplus     = max(Prepared Quantity - Actual Demand, 0)
Estimated Shortage    = max(Actual Demand - Prepared Quantity, 0)
Preparation Efficiency (%) = (sum(min(Actual Demand, Prepared Quantity)) / sum(Prepared Quantity)) * 100
```

## Data Limitations

1. **Menu-only real input:** Initially, only a hostel mess menu structure is available. A menu alone cannot establish actual meal demand without historical sales, headcount attendance, and consumption records.
2. **Synthetic demonstration data:** The default dataset (`data/raw/synthetic_meal_demand.csv`) is generated with explicit assumptions (260-student hostel capacity, meal attendance rates, menu popularity tiers, weather, exams, campus events, and Gaussian noise). Every screen flags synthetic data clearly.
3. **Not validated on real cafeteria operations:** High R2 scores on synthetic data reflect recovery of the documented generator rules and must not be interpreted as real-world operational accuracy.
4. **Estimated surplus versus actual waste:** The application measures *estimated surplus* relative to demand, not physically weighed kitchen leftovers. It intentionally omits financial savings or environmental impact claims until verified unit costs and waste weights are supplied.
