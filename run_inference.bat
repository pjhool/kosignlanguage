@echo off
chcp 65001 > nul
echo ========================================
echo 실시간 수화 인식 시작
echo ========================================
echo.

cd /d "%~dp0"
set PYTHONUTF8=1
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"

"%PY%" main.py inference --model models/saved_models/sign_language_model.h5

pause
