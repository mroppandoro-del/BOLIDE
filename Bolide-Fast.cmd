@echo off
setlocal
if "%~1"=="" (
    echo Drop a GGUF or local SafeTensors folder onto Bolide-Fast.cmd
    echo Cooperative CUDA is used only after local validation.
    pause
    exit /b 1
)
python "%~dp0gen25\launch.py" "%~f1" --interactive --fast
if errorlevel 1 pause
