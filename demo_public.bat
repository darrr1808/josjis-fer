@echo off
setlocal EnableExtensions
title Josjis FER demo - PUBLIC link (cloudflared tunnels)
cd /d "C:\Users\darre\.kiro\crew\workspace\josjis_fer\"
if errorlevel 1 ( echo [error] repo not found: C:\Users\darre\.kiro\crew\workspace\josjis_fer\ & pause & exit /b 1 )
set "PY=C:\Users\darre\.kiro\crew\workspace\josjis_fer\.venv\Scripts\python.exe"
if not exist "%PY%" ( echo [error] venv python not found: "%PY%" & pause & exit /b 1 )
set "PYTHONPATH="
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

rem stop a previous demo server on 8505
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8505 " ^| findstr LISTENING') do taskkill /F /PID %%a >nul 2>&1

echo ======================================================================
echo  Josjis FER demo  -  PUBLIC link (your GPU laptop, shared via Cloudflare)
echo  Starts 2 quick tunnels + Streamlit; the console prints:
echo     PUBLIC APP     https://....trycloudflare.com   ^<-- share this one
echo     PUBLIC STREAM  https://....trycloudflare.com   (used by the Live tab)
echo  URLs change on every run. Stop = Ctrl+C.
echo ======================================================================
"%PY%" scripts\share_app.py --fps 30 --default-source "Test images (RAF-DB)"
echo.
echo Demo stopped.
if not defined DEMO_NO_PAUSE pause
endlocal
