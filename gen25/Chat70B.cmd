@echo off
setlocal
set "target=%~dp0..\.deps\70b\Llama-3.3-70B-Instruct-IQ2_XXS.gguf"
python "%~dp0launch.py" "%target%" --fast --interactive --tokens 64 %*
if errorlevel 1 pause
