@echo off
setlocal
set "target=%~dp0..\.deps\70b\Llama-3.3-70B-Instruct-IQ2_XXS.gguf"
set "draft=%USERPROFILE%\Downloads\Llama-3.2-3B-Instruct-Q4_K_S.gguf"
if not exist "%draft%" (
    echo Local draft unavailable. Starting scalar mode.
    call "%~dp0Chat70B.cmd" %*
    exit /b
)
python "%~dp0launch.py" "%target%" --iq batch --verify draft --draft "%draft%" --depth 3 --threads 12 --tokens 64 --interactive %*
if errorlevel 1 pause
