@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=..\guitar-studio\.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo Guitar Studio requires a local Python environment. See requirements.txt.
    pause
    exit /b 1
)
"%PYTHON%" -B -X utf8 -m studio web %*
if errorlevel 1 pause
