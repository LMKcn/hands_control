@echo off
rem Open the hands_control settings & launcher GUI.
cd /d "%~dp0"
set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\pythonw.exe"
if not exist ".venv\Scripts\pythonw.exe" if defined PY set "PY=.venv\Scripts\python.exe"
if not defined PY (
  where pythonw >nul 2>nul && set "PY=pythonw"
)
if not defined PY (
  where python >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo Python 3.10-3.13 was not found. Install Python or create .venv first.
  exit /b 1
)
start "" %PY% -m hands_control --gui %*
