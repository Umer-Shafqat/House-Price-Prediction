@echo off
REM Opens the project notebook in your browser (run setup_windows.bat first, once).
cd /d "%~dp0"
if not exist "data\zameen-updated.csv" (
    echo WARNING: data\zameen-updated.csv not found. Read data\PUT_DATASET_HERE.txt
    pause
)
call venv\Scripts\activate.bat
jupyter notebook Pakistan_House_Price_Prediction.ipynb
