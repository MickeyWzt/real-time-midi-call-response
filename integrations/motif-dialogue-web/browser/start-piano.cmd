@echo off
setlocal
cd /d "%~dp0"
python -X utf8 "scripts\local_piano.py" %*
if errorlevel 1 pause
