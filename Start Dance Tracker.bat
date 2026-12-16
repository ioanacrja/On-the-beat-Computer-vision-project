@echo off
title Dance Feet Tracker
cd /d "%~dp0"

rem First run only: create the Python environment and install the packages.
if not exist ".venv\Scripts\python.exe" (
    echo Setting up for the first time, this can take a few minutes...
    python -m venv .venv || goto :error
    ".venv\Scripts\python" -m pip install -r requirements.txt || goto :error
)

echo.
echo Starting Dance Feet Tracker. Your browser will open in a moment.
echo Keep this window open while you use the app. Close it to stop the app.
echo.
".venv\Scripts\python" -m streamlit run app.py --server.headless false --browser.gatherUsageStats false
if errorlevel 1 goto :error
goto :eof

:error
echo.
echo Something went wrong. Make sure Python is installed (python.org) and try again.
pause
