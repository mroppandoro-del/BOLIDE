@echo off
cd /d "%~dp0"
python -m venv .venv || goto fail
.venv\Scripts\python.exe -m pip install -r gen25/requirements.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu --only-binary=llama-cpp-python llama-cpp-python==0.3.18 || goto fail
.venv\Scripts\python.exe -c "import tkinter, llama_cpp, gguf, psutil, zstandard" || goto fail
echo Ready. Open Start-BOLIDE.cmd to chat.
pause
exit /b 0
:fail
echo Setup failed. Check Python 3.11 x64, PATH and your internet connection.
pause
exit /b 1
