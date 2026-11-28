@echo off
rem One-time setup for the demo on Windows: creates .venv and installs everything into it.
rem Needs Python 3.11-3.13 from https://www.python.org/downloads/ and an internet connection.
rem Takes 5-10 minutes and about 2 GB of disk. Safe to run again.
setlocal
cd /d "%~dp0"

rem ---- find a suitable Python (the "py" launcher first, then "python")
set "PY="
for %%V in (3.12 3.13 3.11) do (
    if not defined PY (
        py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
    )
)
if not defined PY (
    python -c "import sys; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 14))" >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo.
    echo Python 3.11, 3.12 or 3.13 is needed but wasn't found.
    echo Install Python 3.12 from https://www.python.org/downloads/
    echo During the install, tick "Add python.exe to PATH". Then run this again.
    goto fail
)
echo.
echo ==^> Using %PY%

rem ---- virtual environment
if not exist ".venv\Scripts\python.exe" (
    echo.
    echo ==^> Creating the environment in .venv
    %PY% -m venv .venv
    if errorlevel 1 goto fail
)
set "VPY=.venv\Scripts\python.exe"
"%VPY%" -m pip install --quiet --upgrade pip
if errorlevel 1 goto fail

rem ---- packages (CPU-only PyTorch: much smaller download, and the demo doesn't need a GPU)
echo.
echo ==^> Installing PyTorch (CPU) - the largest download, please wait
"%VPY%" -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto fail
echo.
echo ==^> Installing the other packages
"%VPY%" -m pip install --quiet -r requirements-demo.txt
if errorlevel 1 goto fail

rem ---- models
echo.
echo ==^> Checking the trained models
"%VPY%" fetch_models.py
if errorlevel 1 goto fail

echo.
echo ==^> Setup finished. Double-click start_demo.bat to run the demo.
if /i not "%~1"=="/nopause" pause
exit /b 0

:fail
echo.
echo Setup did not finish. Scroll up to see what went wrong.
if /i not "%~1"=="/nopause" pause
exit /b 1
