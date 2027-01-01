@echo off
rem Safe test: run the full camera + gesture pipeline but never move the real pointer.
cd /d "%~dp0"
set "PY="
if defined HANDS_CONTROL_PYTHON if exist "%HANDS_CONTROL_PYTHON%" set "PY=%HANDS_CONTROL_PYTHON%"
if not defined PY if exist "%LOCALAPPDATA%\Python\bin\python.exe" set "PY=%LOCALAPPDATA%\Python\bin\python.exe"
if not defined PY if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not defined PY for /f "delims=" %%I in ('where python 2^>nul ^| find /v /i "WindowsApps"') do if not defined PY set "PY=%%I"
if not defined PY for /d %%D in ("C:\Python3*") do if not defined PY if exist "%%~D\python.exe" set "PY=%%~D\python.exe"
if not defined PY (
  where py >nul 2>nul && set "PY=py -3"
)
if not defined PY (
  echo Python 3.12+ was not found. Run setup_runtime.cmd after installing Python.
  exit /b 1
)
if /i "%PY%"=="py -3" (
  py -3 -m hands_control --dry-run --verbose %*
) else (
  "%PY%" -m hands_control --dry-run --verbose %*
)