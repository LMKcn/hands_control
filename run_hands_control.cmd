@echo off
rem Launch hands_control (real mouse control). Press F8 to pause, F9 to quit.
cd /d "%~dp0"
set "PY="
if defined HANDS_CONTROL_PYTHON if exist "%HANDS_CONTROL_PYTHON%" set "PY=%HANDS_CONTROL_PYTHON%"
if not defined PY (
  where python >nul 2>nul && set "PY=python"
)
if not defined PY (
  where py >nul 2>nul && set "PY=py -3"
)
if not defined PY (
  echo Python 3.12+ was not found. Run setup_runtime.cmd after installing Python.
  exit /b 1
)
%PY% -m hands_control %*
