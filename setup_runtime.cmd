@echo off
rem Create/refresh the hands_control runtime outside the project folder:
rem   %LOCALAPPDATA%\hands_control\venv
rem Keeping the venv outside a possibly Low-integrity workspace lets Windows
rem webcam APIs work normally. Requires Python 3.12+ (tested with 3.12 and 3.15).
setlocal
set "VENV=%LOCALAPPDATA%\hands_control\venv"
set "BASE="
where py >nul 2>nul && set "BASE=py -3.12"
if not defined BASE (
  where python >nul 2>nul && set "BASE=python"
)
if not defined BASE (
  echo Python 3.12+ was not found. Install Python x64 first.
  exit /b 1
)
if not exist "%VENV%\Scripts\python.exe" (
  %BASE% -m venv "%VENV%" || exit /b 1
)
"%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check -r "%~dp0requirements.txt" || exit /b 1
"%VENV%\Scripts\python.exe" -c "import mediapipe, cv2, numpy, tkinter; print('runtime OK:', mediapipe.__version__, cv2.__version__, numpy.__version__)" || exit /b 1
echo Runtime ready: %VENV%
echo Launch with run_gui.cmd or run_dry_run.cmd
