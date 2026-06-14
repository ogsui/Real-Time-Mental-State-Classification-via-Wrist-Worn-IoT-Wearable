@echo off
echo ============================================================
echo    NeuroPulse - Complete System Simulator
echo ============================================================
echo.
echo Starting Backend Server and ESP32 Simulator...
echo.

REM Start backend in a new window
echo [1/2] Starting Backend Server on port 8000...
start "NeuroPulse Backend" cmd /k "cd /d %~dp0 && venv\Scripts\activate && python backend/main.py"
timeout /t 3 /nobreak > nul

REM Start simulator in a new window
echo [2/2] Starting ESP32 Simulator...
start "ESP32 Simulator" cmd /k "cd /d %~dp0 && venv\Scripts\activate && python esp32_simulator.py"

echo.
echo ============================================================
echo System Started!
echo ============================================================
echo.
echo Windows opened:
echo   1. NeuroPulse Backend - http://localhost:8000
echo   2. ESP32 Simulator - Sending realistic sensor data
echo.
echo To view the dashboard, open: http://localhost:8000/docs
echo.
echo Press any key to exit this window...
pause > nul
