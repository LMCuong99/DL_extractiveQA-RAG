@echo off
chcp 65001 >nul
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    set "PY_EXE=.venv\Scripts\python.exe"
) else if exist "%USERPROFILE%\miniconda3\envs\dev_env\python.exe" (
    set "PY_EXE=%USERPROFILE%\miniconda3\envs\dev_env\python.exe"
) else (
    set "PY_EXE=python"
)

echo [INFO] Su dung Python: %PY_EXE%
echo [INFO] Dang khoi dong Ung dung Extractive QA ^& Chatbot RAG tai http://127.0.0.1:7860 ...
"%PY_EXE%" demo\app.py %*
