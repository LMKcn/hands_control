@echo off
rem Open the hands_control settings & launcher GUI (gesture + eViacam head control).
cd /d "%~dp0"
set "PY="
if defined HANDS_CONTROL_PYTHON if exist "%HANDS_CONTROL_PYTHON%" set "PY=%HANDS_CONTROL_PYTHON%"
if not defined PY if exist "%LOCALAPPDATA%\Python\bin\pythonw.exe" set "PY=%LOCALAPPDATA%\Python\bin\pythonw.exe"
if not defined PY if exist "%~dp0.venv\Scripts\pythonw.exe" set "PY=%~dp0.venv\Scripts\pythonw.exe"
if not defined PY for /f "delims=" %%I in ('where pythonw 2^>nul ^| find /v /i "WindowsApps"') do if not defined PY set "PY=%%I"
if not defined PY for /d %%D in ("C:\Python3*") do if not defined PY if exist "%%~D\pythonw.exe" set "PY=%%~D\pythonw.exe"
if not defined PY for /f "delims=" %%I in ('where python 2^>nul ^| find /v /i "WindowsApps"') do if not defined PY set "PY=%%I"
if not defined PY for /d %%D in ("C:\Python3*") do if not defined PY if exist "%%~D\python.exe" set "PY=%%~D\python.exe"
if not defined PY (
  echo Python 3.12+ was not found. Run setup_runtime.cmd after installing Python.
  exit /b 1
)
start "" "%PY%" -m hands_control --gui %*