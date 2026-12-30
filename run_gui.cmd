@echo off
rem Open the hands_control settings & launcher GUI.
cd /d "%~dp0"
set "PY="
if defined HANDS_CONTROL_PYTHON if exist "%HANDS_CONTROL_PYTHON%" set "PY=%HANDS_CONTROL_PYTHON%"
if not defined PY if exist "%LOCALAPPDATA%\hands_control\venv\Scripts\pythonw.exe" set "PY=%LOCALAPPDATA%\hands_control\venv\Scripts\pythonw.exe"
if not defined PY if exist ".venv\Scripts\pythonw.exe" set "PY=.venv\Scripts\pythonw.exe"
if not defined PY if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY (
  where pythonw >nul 2>nul && set "PY=pythonw"
)
if not defined PY (
  where python >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo Python 3.12 with project dependencies was not found. See README "????".
  exit /b 1
)
start "" %PY% -m hands_control --gui %*
