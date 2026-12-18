@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run SETUP.cmd first.
  pause
  exit /b 1
)
echo Downloading the ERCOT reports that are not archived yet.
echo ERCOT lists a report for about seven days. After a week without a capture this takes about ten minutes.
set "PYTHONPATH=%~dp0src"
".venv\Scripts\python.exe" -m texasgrid.nodes --capture
pause
