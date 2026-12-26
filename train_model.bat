@echo off
chcp 65001 > nul
echo ========================================
echo 모델 학습 시작
echo ========================================
echo.

cd /d "%~dp0"
set PYTHONUTF8=1
set "PY=python"
if exist ".venv-gpu\Scripts\python.exe" set "PY=.venv-gpu\Scripts\python.exe"

"%PY%" main.py train --data data/raw
if errorlevel 1 (
    echo.
    echo [오류] 학습이 실패했습니다. 위 메시지를 확인해주세요.
    pause
    exit /b 1
)

echo.
echo 학습이 완료되었습니다!
echo 모델 파일: models/saved_models/sign_language_model.h5
echo.
pause
