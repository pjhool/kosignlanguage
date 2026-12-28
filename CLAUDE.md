# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 개요

웹캠 영상에서 MediaPipe로 손 랜드마크를 추출하고, Keras 시계열 모델(LSTM/GRU/Transformer)로 수화 **단어**를 분류해 텍스트와 음성(TTS)으로 출력하는 Python 프로젝트. 주석, 로그, 문서는 한국어로 작성한다.

`ROADMAP.md`의 미완료 항목(GUI, 문장 인식, 웹/모바일, API)은 코드에 없다. `papers/2404.00925v1.pdf`는 SignLLM 논문(LLM 기반 수화 번역)이며 참고 자료일 뿐 구현되어 있지 않다.

## 명령어

모든 명령은 저장소 루트에서 실행한다(`config.yaml`, `data/`, `models/`를 상대 경로로 연다).

```bash
setup_gpu.bat                        # Windows + NVIDIA: .venv-gpu와 .venv 생성 (uv 필요)
pip install -r requirements.txt      # 그 외 환경

python main.py collect --label "안녕하세요" --samples 100 --frames 30   # SPACE 녹화 시작/정지, Q 종료
python main.py train --data data/raw                                   # 웹캠 녹화 데이터 전용
.venv\Scripts\python tools/extract_aihub.py --videos dataset_sample --words 1501-1520 --workers 3   # AI Hub 영상 → data/raw
.venv\Scripts\python tools/check_dataset.py                             # 불량 샘플 점검 (읽기만 함)
.venv\Scripts\python tools/make_sample_manifest.py                      # 샘플 목록 파일. --extra-none으로 1521번 이후 단어를 "동작 없음"에 추가
.venv-gpu\Scripts\python main.py train --manifest data/processed/sample_check.csv --batch-size 8   # AI Hub 샘플 학습. --no-augment로 증강 끄기, --boundaries label로 형태소 구간 사용
.venv\Scripts\python tools/check_segments.py                            # 실시간 구간 찾기를 형태소 구간과 비교
.venv\Scripts\python tools/check_model.py                               # 추론 환경에서 같은 예측이 나오는지 확인
python main.py inference   # 가장 최근 모델. --model로 지정 가능. Q 종료, S TTS 토글, R 버퍼 리셋
python main.py --config other.yaml train   # --config는 서브커맨드 앞에 둔다
```

Python은 3.9~3.11을 쓴다(고정된 pandas/TensorFlow 버전의 제약. `install.bat`의 "3.8 이상" 안내는 틀림).

### 로컬 GPU 환경 (Windows)

- `.venv-gpu`: 학습 전용. TensorFlow 2.10.1(Windows 네이티브 GPU를 지원하는 마지막 버전), 의존성은 `requirements-gpu.txt`. CUDA 11.2/cuDNN 8.1 DLL은 `tools/install_cuda.py`가 `.venv-gpu/cuda/bin`에 넣고 `sitecustomize.py`로 PATH에 추가한다. 시스템 CUDA는 쓰지 않는다.
- `.venv`: 수집과 추론. TensorFlow 2.15 CPU, 의존성은 `requirements.txt`.
- 둘을 합칠 수 없다. TensorFlow 2.10은 protobuf 3.20 미만, 설치 가능한 mediapipe는 protobuf 4 이상을 요구한다. 그래서 학습 경로(`main.py train`, `src/train.py`, `src/model.py`, `utils/visualization.py`)에서 MediaPipe나 TTS를 import하면 안 된다.
- 모델과 `label_encoder.pkl`은 `.venv-gpu`에서 저장하고 `.venv`에서 읽는다. 모델은 `.h5`를 유지하고(TensorFlow 2.10은 `.keras`를 지원하지 않는다) scikit-learn 버전을 두 파일에서 같게 둔다.
- GPU 확인: `.venv-gpu\Scripts\python.exe tools\check_gpu.py`
- `model.recurrent_dropout`이 0보다 크면 LSTM/GRU가 cuDNN을 쓰지 못한다. GTX 1060에서 측정했을 때 에폭당 0.45초가 6.34초로 늘었고, CPU(1.36초)보다 느렸다.

### 테스트

자동 테스트는 `python -m pytest`로 두 환경에서 실행한다(합성 데이터만 쓴다). 학습 환경에는 MediaPipe가 없어 추출과 추론 테스트를 건너뛴다. Windows에서는 MediaPipe를 scikit-learn, TensorFlow보다 먼저 import해야 DLL 오류가 나지 않는다(`tests/conftest.py`). 린터 설정은 없다. `test_system.py`는 카메라, 화면, 스피커가 필요한 수동 점검 스크립트다. 각 함수가 assert 대신 True/False를 반환하므로 pytest로 돌리면 실패해도 통과로 나온다.

```bash
python -m pytest tests/test_sequence.py -k direction               # 자동 테스트 하나만
python test_system.py                                              # 전체 점검
python -c "import test_system as t; print(t.test_config())"        # 하나만 (test_directories, test_camera, test_mediapipe, test_tts)
python -m src.model            # 하드웨어 없이 모델 출력 shape 확인
python -m src.preprocessing    # 하드웨어 없이 정규화 확인
```

### Docker

`docker-run.bat` / `docker-run.sh`는 메뉴 방식이다. 직접 실행하려면 `docker-compose --profile training up trainer`, `docker-compose --profile inference up inference`. compose 파일이 `/dev/video0`, `/dev/snd`, X11 소켓을 마운트하므로 Linux 호스트를 전제로 한다.

## 아키텍처

```
카메라 → MediaPipeHandler.process_frame → 프레임당 1차원 벡터
  ├ collect:   원본 좌표를 data/raw/<라벨>/*.npy 로 저장, shape (frames, features)
  ├ train:     길이 맞춤 → normalize_landmarks → 학습 → models/saved_models/<학습 시각>/
  └ inference: normalize_landmarks → deque(sequence_length) → 매 프레임 predict → TTS
```

- **AI Hub 데이터는 경로가 다르다.** `tools/extract_aihub.py`가 전체 길이 좌표와 `.json`(구간, 검출 여부, 화면 크기)을 저장하고, 학습은 `--manifest` 목록 파일과 `src/sequence.py`의 전처리를 쓴다. 추론은 모델의 `metadata.json`에 적힌 전처리 버전을 보고 이 모델이면 `src/segmenter.py`로 동작 구간을 찾아 동작이 끝날 때 한 번만 예측하고(`SignRecognizer`), 웹캠 녹화 모델이면 아래의 예전 방식으로 매 프레임 예측한다.
- **폴더 이름이 곧 라벨이다** (웹캠 녹화). AI Hub 학습의 라벨은 목록 파일에 있다. `data/processed`에는 목록 파일과 추출 실패 목록을 두고, `data/labels`는 쓰지 않는다.
- **`.npy`에는 정규화 전 좌표가 저장된다.** 정규화는 학습(`SignLanguageTrainer.preprocess_data`)과 추론(`SignLanguageInference.run`)에서 각각 수행하므로, 전처리를 바꿀 때는 **두 곳을 함께** 고치고 재학습해야 한다. 정규화만 바꾸면 데이터를 다시 수집할 필요는 없다.
- **특징 차원은 `mediapipe` 설정이 결정한다.** Holistic 모드(기본)는 225(포즈 99 + 왼손 63 + 오른손 63, 얼굴 제외), Hands 모드는 `63 × max_num_hands`다. `use_holistic`이나 `max_num_hands`를 바꾸면 기존 데이터와 모델을 쓸 수 없다.
- **학습 결과물은 한 묶음이다.** 학습할 때마다 새 폴더에 저장하고 `metadata.json`에 전처리 버전, 데이터 버전, 설정, 커밋을 남긴다. 추론은 이 기록이 현재 설정과 다르면 시작하지 않는다(`src/artifacts.py`). 전처리 계산을 바꾸면 그 파일의 버전을 올린다. 추론은 모델 파일과 같은 폴더에서 `label_encoder.pkl`(필수)과 `preprocessor.pkl`을 찾는다. 모델을 옮길 때 함께 옮긴다.
- `src/__init__.py`와 `utils/__init__.py`는 하위 모듈을 처음 쓸 때 import한다(PEP 562 `__getattr__`). `main.py`도 모드별로 import한다.
- 모델은 Functional API로 만든다. 사용자 정의 레이어를 추가하면 `register_keras_serializable`과 `get_config`가 있어야 추론에서 불러올 수 있다.
- `src/*.py`에는 `main.py`와 별개로 자체 CLI가 있다. 학습 절차는 `SignLanguageTrainer.run_folder`(웹캠 녹화)와 `run_manifest`(AI Hub)에 있다.

### 효과가 없는 설정과 코드

- `model.input_dim`(63)은 읽기만 하고 쓰지 않는다. `model.num_classes`는 학습 시 실제 라벨 수로 덮어쓴다.
- `LandmarkPreprocessor`의 scaler는 `fit`이 호출되지 않는다. `preprocessor.pkl`에는 미학습 scaler가 들어 있고, 실제로 쓰이는 것은 `normalize_landmarks`뿐이다.
- `create_sequences`, `augment_landmarks`, `filter_landmarks`는 파이프라인에 연결되어 있지 않다. 증강은 `src/augment.py`를 쓴다.
- `.env.example`의 변수 중 compose가 참조하는 것은 `DISPLAY`뿐이며, Python 코드는 환경 변수를 읽지 않는다.

## 알려진 문제

고치면 해당 항목을 삭제할 것.

1. **손 미검출 판정 오류:** `extract_landmarks`는 손이 없어도 0으로 채운 벡터를 반환해 `landmarks.size > 0`이 항상 참이다. 그 결과 빈 프레임이 녹화되고 추론 버퍼에도 들어가며, `test_mediapipe`는 손이 없어도 성공한다. 검출 여부는 `landmarks.any()`로 구분할 수 있다.
2. **양손 정규화:** `normalize_landmarks`는 벡터 전체를 0번 점 기준으로 옮긴다. 두 번째 손도 첫 번째 손목 기준이 되고, 없는 손의 0 패딩은 0이 아닌 값이 된다. Holistic 모드의 0번 점은 손목이 아니라 코다. Hands 모드는 왼손/오른손을 구분하지 않고 MediaPipe가 반환한 순서대로 넣는다.
3. **GPU 이미지 빌드 실패:** `Dockerfile.gpu`가 설치하는 `tensorflow-gpu==2.15.0`은 PyPI에 없다(마지막 버전 2.12.0).
