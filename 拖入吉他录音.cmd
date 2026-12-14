@echo off
setlocal
chcp 65001 >nul
if "%~1"=="" (
  call "%~dp0启动浮音吉他.cmd"
  exit /b
)
cd /d "%~dp0guitar-studio"
if not exist ".venv\Scripts\python.exe" (
  echo 请先运行 guitar-studio 里的 setup.cmd 安装独立环境。
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -m studio take %*
if errorlevel 1 (
  pause
  exit /b 1
)
echo 已保存原句、回应、连听版和逐弦记录。请试听上面的 dialogue.wav。
pause
