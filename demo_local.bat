@echo off
setlocal EnableExtensions
title Josjis FER demo - local GPU (RX 6700S / DirectML)
cd /d "C:\Users\darre\.kiro\crew\workspace\josjis_fer\"
if errorlevel 1 ( echo [error] repo not found: C:\Users\darre\.kiro\crew\workspace\josjis_fer\ & pause & exit /b 1 )
set "PY=C:\Users\darre\.kiro\crew\workspace\josjis_fer\.venv\Scripts\python.exe"
if not exist "%PY%" ( echo [error] venv python not found: "%PY%" & pause & exit /b 1 )
set "PYTHONPATH="
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "LIVE_DEFAULT_SOURCE=Test images (RAF-DB)"
set "LIVE_FPS=30"

rem stop a previous demo server if it is still on 8505
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8505 " ^| findstr LISTENING') do taskkill /F /PID %%a >nul 2>&1

echo ======================================================================
echo  Josjis FER demo  -  LOCAL GPU mode
echo  App       : http://localhost:8505   (browser opens in ~8 s)
echo  Device    : Auto -^> RX 6700S DirectML (falls back to iGPU, then CPU)
echo  Checkpoint: E5 (UG-DSF) preselected on GPU
echo  Live tab  : source preselected to "Test images (RAF-DB)"
echo  Stop      : close this window or press Ctrl+C
echo ======================================================================
if /i not "%~1"=="test" start "" /min cmd /c "timeout /t 8 /nobreak >nul & start http://localhost:8505"
"%PY%" -m streamlit run app.py --server.port 8505 --browser.gatherUsageStats false
echo.
echo Demo server stopped.
if not defined DEMO_NO_PAUSE pause
endlocal
