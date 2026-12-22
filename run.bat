@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto :sync_deps

set "PYEXE="

where py >nul 2>nul
if %errorlevel%==0 (
    for /f "delims=" %%P in ('py -3 -c "import sys; print(sys.executable) if sys.version_info >= (3, 10) else None" 2^>nul') do (
        if not defined PYEXE if not "%%P"=="None" (
            echo "%%P" | findstr /i "WindowsApps" >nul
            if errorlevel 1 set "PYEXE=%%P"
        )
    )
)

if not defined PYEXE (
    for /f "delims=" %%C in ('where python 2^>nul') do (
        if not defined PYEXE (
            echo "%%C" | findstr /i "WindowsApps" >nul
            if errorlevel 1 (
                "%%C" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
                if not errorlevel 1 set "PYEXE=%%C"
            )
        )
    )
)

for %%V in (Python313 Python312 Python311 Python310) do (
    if not defined PYEXE if exist "%LOCALAPPDATA%\Programs\Python\%%V\python.exe" (
        "%LOCALAPPDATA%\Programs\Python\%%V\python.exe" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
        if not errorlevel 1 set "PYEXE=%LOCALAPPDATA%\Programs\Python\%%V\python.exe"
    )
)

if not defined PYEXE (
    for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do (
        if not defined PYEXE if exist "%%D\python.exe" (
            "%%D\python.exe" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
            if not errorlevel 1 set "PYEXE=%%D\python.exe"
        )
    )
)

if not defined PYEXE goto :python_error

echo Creating virtual environment using %PYEXE%...
"%PYEXE%" -m venv .venv
if errorlevel 1 goto :venv_error

echo Installing dependencies...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :deps_error
copy /y requirements.txt ".venv\installed-requirements.txt" >nul
goto :run

:sync_deps
fc /b requirements.txt ".venv\installed-requirements.txt" >nul 2>nul
if errorlevel 1 (
    echo Updating dependencies...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto :deps_error
    copy /y requirements.txt ".venv\installed-requirements.txt" >nul
)

:run
echo.
echo Starting Hybim AI at http://127.0.0.1:5000
echo Press Ctrl+C to stop.
echo.
".venv\Scripts\python.exe" app.py
if errorlevel 1 pause
goto :eof

:python_error
echo.
echo Could not find Python 3.10+. Install it from https://python.org and try again.
pause
exit /b 1

:venv_error
echo.
echo Failed to create the Python virtual environment (.venv). Check your Python installation and permissions, then try again.
pause
exit /b 1

:deps_error
echo.
echo Failed to install or update Python dependencies from requirements.txt. Check the pip output above and try again.
pause
exit /b 1
