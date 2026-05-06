@echo off
setlocal EnableDelayedExpansion

echo ============================================================
echo Daily Stock Selection Scan - TEST MODE
echo ============================================================
echo.

set "PYTHON=C:\Users\82656\.conda\envs\shortml\python.exe"
set "PROJECT_DIR=D:\ShortMLProject"

cd /d "%PROJECT_DIR%"
if errorlevel 1 (
    echo [ERROR] Cannot change to project directory: %PROJECT_DIR%
    pause
    exit /b 1
)

echo [TEST] Step 1: Baseline selector...
"%PYTHON%" -u experiments\daily_selector.py --mode baseline
echo [TEST] Baseline exit code: %errorlevel%
echo.

echo [TEST] Step 2: N-Shape selector...
"%PYTHON%" -u experiments\daily_selector.py --mode n_shape --min-prefix 0
echo [TEST] N-Shape exit code: %errorlevel%
echo.

echo [TEST] Step 3: Adaptive MA scanner...
"%PYTHON%" -u _scan_ma_adaptive.py
echo [TEST] Adaptive MA exit code: %errorlevel%
echo.

echo [TEST] Done. Check exit codes above.
pause
