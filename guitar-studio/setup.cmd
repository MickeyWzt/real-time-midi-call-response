@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
   python -m venv .venv
   if errorlevel 1 exit /b 1
)
".venv\Scripts\python.exe" -m pip install --only-binary=:all: -r requirements.txt
if errorlevel 1 (
    echo 安装失败，请检查网络与 Python 版本。
    pause
    exit /b 1
)
".venv\Scripts\python.exe" tools\fetch_assets.py
if errorlevel 1 (
    echo 模型或试听校验未通过。可从发行页下载资源包后按 README 手动导入。
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -c "from studio.engine import warmup;warmup()"
if errorlevel 1 exit /b 1
echo 吉他环境已就绪。
