@echo off
echo ============================================
echo  Quant Trading Dashboard - Installation
echo ============================================
echo.

python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python not found. Install Python 3.10+ first.
    pause
    exit /b 1
)

echo [1/3] Upgrading pip...
python -m pip install --upgrade pip

echo [2/3] Installing core dependencies...
python -m pip install streamlit plotly pandas numpy yfinance scikit-learn statsmodels scipy polars requests websocket-client pyarrow

echo [3/3] Installing quant libraries...
python -m pip install ta vectorbt

echo.
echo ============================================
echo  Installation Complete!
echo  Run: streamlit run app.py
echo ============================================
pause