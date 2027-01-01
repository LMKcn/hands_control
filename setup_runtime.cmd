@echo off
rem Install/refresh hands_control dependencies in the single host Python environment.
setlocal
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
  py -3 -m pip install --disable-pip-version-check -r "%~dp0requirements.txt" || exit /b 1
  py -3 -c "import mediapipe, cv2, numpy, tkinter; print('environment OK:', mediapipe.__version__, cv2.__version__, numpy.__version__)" || exit /b 1
) else (
  "%PY%" -m pip install --disable-pip-version-check -r "%~dp0requirements.txt" || exit /b 1
  "%PY%" -c "import mediapipe, cv2, numpy, tkinter; print('environment OK:', mediapipe.__version__, cv2.__version__, numpy.__version__)" || exit /b 1
)
echo Dependencies are installed in: (%PY%)
echo Launch with run_gui.cmd or run_dry_run.cmd