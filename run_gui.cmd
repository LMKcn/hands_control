@echo off
rem Open the hands_control settings & launcher GUI using the host Python environment.
cd /d "%~dp0"
set "PY="
if defined HANDS_CONTROL_PYTHON if exist "%HANDS_CONTROL_PYTHON%" set "PY=%HANDS_CONTROL_PYTHON%"
if not defined PY (
  where pythonw >nul 2>nul && set "PY=pythonw"
)
if not defined PY (
  where python >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo Python 3.12+ was not found. Run setup_runtime.cmd after installing Python.
  exit /b 1
)
start "" %PY% -m hands_control --gui %*
