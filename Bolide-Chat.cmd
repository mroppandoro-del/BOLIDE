@echo off
setlocal
if "%~1"=="" (
    echo Drop a local chat model onto Bolide-Chat.cmd to start.
    pause
    exit /b 1
)
echo BOLIDE Chat    /new clears history    /exit quits
set "PY=python"
if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
"%PY%" "%~dp0gen25\launch.py" "%~f1" --chat --context 2048 --tokens 256
if errorlevel 1 pause
