@echo off
title Super Hexagon Recorder
echo.
echo  Checking for Python...
echo.

where python >nul 2>nul
if %errorlevel% neq 0 (
    echo  Python not found!
    echo.
    echo  Please install Python first:
    echo    1. Go to https://www.python.org/downloads/
    echo    2. Download Python 3.10 or newer
    echo    3. IMPORTANT: Check "Add Python to PATH" during install
    echo    4. Run this script again
    echo.
    pause
    exit /b 1
)

python --version
echo.
echo  Starting recorder...
echo.
python "%~dp0record.py"
pause
