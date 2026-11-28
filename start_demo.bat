@echo off
rem Start the handwriting demo (Windows). Double-click this file.
rem Runs setup the first time, then opens the demo in your browser.
setlocal
cd /d "%~dp0"
set "VPY=.venv\Scripts\python.exe"

if exist "%VPY%" "%VPY%" -c "import gradio, torch, sklearn" >nul 2>&1
if not exist "%VPY%" goto setup
if errorlevel 1 goto setup
goto run

:setup
echo First run: setting things up (5-10 minutes, only needed once).
call setup.bat /nopause
if errorlevel 1 (
    pause
    exit /b 1
)

:run
"%VPY%" demo.py --web %*
if errorlevel 1 pause
