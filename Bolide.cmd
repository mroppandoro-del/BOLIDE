@echo off
setlocal
if "%~1"=="" (
    echo Drop a GGUF file or local SafeTensors model folder onto Bolide.cmd
    pause
    exit /b 1
)
python "%~dp0gen25\launch.py" "%~f1" --interactive
if errorlevel 1 pause
