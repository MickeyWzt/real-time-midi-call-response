@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0guitar-studio"
if not exist ".venv\Scripts\python.exe" (
  echo 请先运行 guitar-studio 里的 setup.cmd 安装独立环境。
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -m studio web %*
if errorlevel 1 pause
