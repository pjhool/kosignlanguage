@echo off
chcp 65001 > nul
setlocal
cd /d "%~dp0"
echo ========================================
echo 로컬 GPU 학습 환경 설치 (Windows, NVIDIA)
echo ========================================
echo.

where uv > nul 2>&1
if errorlevel 1 (
    echo [오류] uv가 설치되어 있지 않습니다. 아래 주소를 참고해 설치한 뒤 다시 실행해주세요.
    echo https://docs.astral.sh/uv/getting-started/installation/
    goto fail
)

where nvidia-smi > nul 2>&1
if errorlevel 1 (
    echo [오류] NVIDIA 드라이버를 찾을 수 없습니다.
    goto fail
)

:: Python과 패키지를 모두 프로젝트 폴더 안에 둔다
set PYTHONUTF8=1
set "UV_PYTHON_INSTALL_DIR=%~dp0.uv-python"
set "UV_CACHE_DIR=%~dp0.uv-cache"

echo [1/4] 학습 환경 설치 중 (.venv-gpu)...
if not exist ".venv-gpu\Scripts\python.exe" uv venv --managed-python --python 3.10 .venv-gpu
if errorlevel 1 goto fail
uv pip install --python .venv-gpu\Scripts\python.exe -r requirements-gpu.txt
if errorlevel 1 goto fail

echo.
echo [2/4] CUDA 11.2, cuDNN 8.1 설치 중 (약 1.5GB 다운로드)...
.venv-gpu\Scripts\python.exe tools\install_cuda.py
if errorlevel 1 goto fail

echo.
echo [3/4] 데이터 수집, 추론 환경 설치 중 (.venv)...
if not exist ".venv\Scripts\python.exe" uv venv --managed-python --python 3.10 .venv
if errorlevel 1 goto fail
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
if errorlevel 1 goto fail

echo.
echo [4/4] GPU 확인 중...
.venv-gpu\Scripts\python.exe tools\check_gpu.py
if errorlevel 1 goto fail

echo.
echo 설치 완료! collect_data.bat으로 데이터를 모은 뒤 train_model.bat을 실행하세요.
if not defined NO_PAUSE pause
exit /b 0

:fail
echo.
echo [오류] 설치를 끝내지 못했습니다. 위 메시지를 확인해주세요.
if not defined NO_PAUSE pause
exit /b 1
