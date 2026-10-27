@echo off
REM ============================================================
REM  One-time setup: creates a virtual environment and installs
REM  all libraries. Double-click this file (Windows).
REM ============================================================
cd /d "%~dp0"
echo Creating virtual environment (venv)...
python -m venv venv
if errorlevel 1 (
    echo.
    echo ERROR: Python not found. Install Python 3.11 from python.org
    echo and tick "Add python.exe to PATH" during installation.
    pause
    exit /b 1
)
call venv\Scripts\activate.bat
echo Installing libraries (this takes 5-10 minutes the first time)...
python -m pip install --upgrade pip
pip install --no-cache-dir -r requirements.txt
python -m ipykernel install --user --name house-price-ml --display-name "Python (house-price-ml)"
echo.
echo ============================================================
echo  Setup complete. Now double-click  run_notebook.bat
echo ============================================================
pause
