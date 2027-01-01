@echo off
rem Launch the single-file GUI exe from a Medium-integrity folder outside the DSH workspace.
rem (Running a PyInstaller one-file exe directly inside this workspace fails with
rem  "Could not create temporary directory!" because the workspace carries a Low integrity label.)
setlocal
set "SRC=%~dp0release\hands_control.exe"
set "DSTDIR=%LOCALAPPDATA%\hands_control\app"
set "DST=%DSTDIR%\hands_control.exe"
if not exist "%SRC%" (
  echo release\hands_control.exe not found. Build it with: python tools\build_exe.py
  exit /b 1
)
if not exist "%DSTDIR%" mkdir "%DSTDIR%" >nul 2>nul
xcopy /Y /D /Q "%SRC%" "%DST%" >nul
if not exist "%DST%" (
  echo Failed to stage exe to "%DST%".
  exit /b 1
)
start "" "%DST%" %*