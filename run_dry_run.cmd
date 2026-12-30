@echo off
rem Safe test: run the full camera + gesture pipeline but never move the real pointer.
cd /d "%~dp0"
set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY (
  where py >nul 2>nul && set "PY=py -3"
)
if not defined PY (
  where python >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo Python 3.10-3.13 was not found. Install Python or create .venv first.
  exit /b 1
)
%PY% -m hands_control --dry-run --verbose %*
