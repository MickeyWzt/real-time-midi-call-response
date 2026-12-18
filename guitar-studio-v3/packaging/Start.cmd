@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
if not exist "runtime\python.exe" (
 echo Please extract the full Fuyin-Guitar-V3-Windows-x64.zip before starting.
 pause
 exit /b 1
)
"runtime\python.exe" -I -B -X utf8 -m fy.portable %*
if errorlevel 1 (
 echo Startup error. Check the instructions in README.txt.
 if "%~1"=="" pause
 exit /b 1
)
