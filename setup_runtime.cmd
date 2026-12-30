@echo off
rem Install/refresh hands_control dependencies in the single host Python environment.
setlocal
set "PY="
if defined HANDS_CONTROL_PYTHON if exist "%HANDS_CONTROL_PYTHON%" set "PY=%HANDS_CONTROL_PYTHON%"
if not defined PY (
  where python >nul 2>nul && set "PY=python"
)
if not defined PY (
  where py >nul 2>nul && set "PY=py -3"
)
if not defined PY (
  echo Python 3.12+ was not found. Install Python x64 first.
  exit /b 1
)
%PY% -m pip install --disable-pip-version-check -r "%~dp0requirements.txt" || exit /b 1
%PY% -c "import mediapipe, cv2, numpy, tkinter; print('environment OK:', mediapipe.__version__, cv2.__version__, numpy.__version__)" || exit /b 1
echo Dependencies are installed in: (%PY%)
echo Launch with run_gui.cmd or run_dry_run.cmd
