@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" py -3.11 -m venv .venv
if errorlevel 1 (pause & exit /b 1)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (pause & exit /b 1)
".venv\Scripts\python.exe" -m pip install -e . --no-deps
if errorlevel 1 (pause & exit /b 1)
echo Setup complete. Run START_DEMO.cmd and open http://127.0.0.1:8765
pause
