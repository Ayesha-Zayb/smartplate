@echo off
title SmartPlate - Food Demand Intelligence
cd /d "%~dp0"

echo Checking Python environment...
where python >nul 2>nul
if errorlevel 1 (
    echo Python was not found on PATH. Please install Python 3.10 or newer from python.org.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\activate.bat" (
    echo Creating virtual environment in .venv...
    python -m venv .venv
)

call ".venv\Scripts\activate.bat"

echo Installing or verifying dependencies...
pip install --quiet -r requirements.txt

if not exist "models\best_model.joblib" (
    echo Training initial models...
    python scripts\train_models.py --regenerate-data
)

echo Starting SmartPlate in your default browser...
python -m streamlit run app.py
pause
