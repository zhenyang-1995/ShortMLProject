@echo off
setlocal EnableDelayedExpansion

chcp 65001 >nul 2>&1

echo ============================================================
echo Daily Stock Selection Scan - N-Shape + Divergence + Adaptive MA
echo ============================================================
echo.

set "PYTHON=C:\Users\82656\.conda\envs\shortml\python.exe"
set "PROJECT_DIR=D:\ShortMLProject"
set "LOG=%PROJECT_DIR%\signals\scan_log.txt"

cd /d "%PROJECT_DIR%"
if errorlevel 1 (
    echo [ERROR] Cannot change to project directory: %PROJECT_DIR%
    pause
    exit /b 1
)

echo. > "%LOG%"
echo ===== Scan started at %date% %time% ===== >> "%LOG%"

echo [CHECK] Friday check...
"%PYTHON%" -u _check_friday.py >> "%LOG%" 2>&1
if errorlevel 1 (
    echo [INFO] Today is not Friday, skip rolling optimizer.
    echo. >> "%LOG%"
) else (
    echo [0/4] Today is Friday, running rolling MA optimizer...
    echo ----------------------------------------------------------
    "%PYTHON%" -u _rolling_ma_optimizer.py >> "%LOG%" 2>&1
    if errorlevel 1 (
        echo [WARNING] Rolling optimizer failed, using existing config.
    ) else (
        echo [OK] Rolling optimizer completed.
    )
    echo.
)

echo [1/4] Running N-Shape pullback scanner...
echo ----------------------------------------------------------
"%PYTHON%" -u experiments\daily_selector.py --mode n_shape --min-prefix 4 >> "%LOG%" 2>&1
if errorlevel 1 (
    echo [ERROR] N-Shape scanner failed! See %LOG% for details.
    type "%LOG%"
    pause
    exit /b 1
)
echo [OK] N-Shape scanner completed.
echo.

echo [2/4] Running MACD divergence scanner...
echo ----------------------------------------------------------
"%PYTHON%" -u experiments\daily_selector.py --mode divergence --min-prefix 0 >> "%LOG%" 2>&1
if errorlevel 1 (
    echo [ERROR] Divergence scanner failed! See %LOG% for details.
    type "%LOG%"
    pause
    exit /b 1
)
echo [OK] Divergence scanner completed.
echo.

echo [3/4] Running adaptive MA pullback scanner...
echo ----------------------------------------------------------
"%PYTHON%" -u _scan_ma_adaptive.py >> "%LOG%" 2>&1
if errorlevel 1 (
    echo [ERROR] Adaptive MA scanner failed! See %LOG% for details.
    type "%LOG%"
    pause
    exit /b 1
)
echo [OK] Adaptive MA scanner completed.
echo.

echo [4/4] Generating combined report...
echo ----------------------------------------------------------
"%PYTHON%" -u _combine_signals.py 2>> "%LOG%"
if errorlevel 1 (
    echo [WARNING] Combined report generation failed.
    type "%LOG%"
) else (
    echo [OK] Combined report generated.
)
echo.

echo ============================================================
echo Scan completed!
echo ============================================================
echo.
echo Log file: %LOG%
echo Output files:
echo   - N-Shape:        signals\signal_n_shape_YYYY-MM-DD.json
echo   - Divergence:     signals\signal_divergence_YYYY-MM-DD.json
echo   - Adaptive MA:    signals\adaptive_ma_YYYY-MM-DD.json
echo   - Combined:       signals\combined_YYYY-MM-DD.txt
echo.
pause