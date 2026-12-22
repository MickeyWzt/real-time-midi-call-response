@echo off
python -X utf8 "%~dp0start_live.py" %*
if errorlevel 1 pause
