# MediaPipe 수화 인식 시스템

웹캠 영상에서 MediaPipe로 손 랜드마크를 추출하고, 시계열 모델(LSTM/GRU/Transformer)로 수화 **단어**를 분류해 텍스트와 음성으로 출력하는 Python 프로젝트입니다. 정해진 단어를 인식하는 프로그램이며, 문장 인식이나 번역은 하지 않습니다.

## 현재 상태

수집, 학습, 실시간 추론 코드는 있지만 **실제 데이터로 학습한 모델과 정확도 결과는 아직 없습니다.** 저장소에도 데이터와 모델이 들어 있지 않으므로, 실시간 인식을 실행하려면 먼저 데이터를 모아 학습해야 합니다.

지금은 단어 5개(힘, 낚시, 노래, 놀다, 누나)를 인식하는 MVP를 준비하고 있습니다. 학습에는 AI Hub 데이터만 사용합니다.

| 단계 | 내용 | 상태 |
|---|---|---|
| 준비 | Windows GPU 학습 환경, 샘플 영상 좌표 추출 시험 | 완료 |
| 1단계 | AI Hub 샘플로 추출, 학습, 실시간 인식이 끝까지 이어지는지 검증 | 예정 |
| 2단계 | 단어 5개의 전체 영상으로 다시 학습하고, 학습에 없는 사람에 대한 정확도 측정 | 예정 |
| MVP 완성 | 웹캠 시험, 오인식과 화면 멈춤 개선 | 예정 |

자세한 계획은 [plan/](plan/README.md)에, 요구사항과 설계는 [specs/](specs/README.md)에 있습니다. 두 문서 모두 초안이고 일정은 확정되지 않았습니다.

## 설치

### Windows + NVIDIA GPU

[uv](https://docs.astral.sh/uv/getting-started/installation/)와 NVIDIA 드라이버가 필요합니다. Python, CUDA, WSL2는 따로 설치하지 않아도 됩니다. CUDA 파일 약 1.5GB를 내려받습니다.

```bat
setup_gpu.bat
```

프로젝트 폴더 안에 두 환경이 만들어집니다. TensorFlow 2.10(Windows에서 GPU를 직접 지원하는 마지막 버전)과 MediaPipe가 요구하는 protobuf 버전이 달라 하나로 합칠 수 없습니다.

| 환경 | 용도 | 실행 |
|---|---|---|
| `.venv-gpu` | 학습 (TensorFlow 2.10 GPU) | `train_model.bat` |
| `.venv` | 데이터 수집, 추론 (TensorFlow 2.15 CPU) | `collect_data.bat`, `run_inference.bat` |

GPU 인식 확인:

```bat
.venv-gpu\Scripts\python.exe tools\check_gpu.py
```

### 그 외 환경

Python 3.9~3.11이 필요합니다.

```bash
pip install -r requirements.txt
```

## 사용 방법

모든 명령은 저장소 루트에서 실행합니다. Windows에서 `setup_gpu.bat`으로 설치했다면 위 표의 `.bat` 파일을 쓰는 것이 가장 간단합니다. 아래 명령을 직접 실행할 때는 `python`을 수집과 추론은 `.venv\Scripts\python.exe`, 학습은 `.venv-gpu\Scripts\python.exe`로 바꿉니다.

### 1. 데이터 수집

```bash
python main.py collect --label "안녕하세요" --samples 100 --frames 30
```

SPACE로 녹화를 시작하고 정지하며, Q로 종료합니다. 좌표가 `data/raw/<단어>/*.npy`로 저장되고 **폴더 이름이 곧 라벨**이 됩니다. 단어마다 반복해 두 단어 이상 모읍니다.

### 2. 모델 학습

```bash
python main.py train --data data/raw
```

`models/saved_models/<학습 시각>/`에 `sign_language_model.h5`, `label_encoder.pkl`, `metadata.json` 등이 저장되어 이전 모델이 남습니다. 추론할 때 함께 읽으므로 모델을 옮길 때는 폴더째 옮깁니다.

AI Hub 영상으로 학습하는 명령은 [CLAUDE.md](CLAUDE.md)의 명령어 절에 있습니다. 이 모델은 아직 실시간 추론에 연결되지 않았습니다.

### 3. 실시간 추론

```bash
python main.py inference
```

| 키 | 동작 |
|---|---|
| Q | 종료 |
| S | 음성 출력 켜기/끄기 |
| R | 시퀀스 버퍼 리셋 |

문제가 생기면 [TROUBLESHOOTING.md](TROUBLESHOOTING.md)를 참고하세요.

### Docker

`docker-compose.yml`은 카메라, 소리, 화면 장치를 연결하므로 Linux 호스트가 필요합니다. GPU용 이미지(`Dockerfile.gpu`)는 현재 빌드되지 않습니다.

```bash
docker-compose --profile training up trainer
docker-compose --profile inference up inference
```

## 동작 방식

```
카메라 → MediaPipe 랜드마크 추출 → 프레임당 1차원 벡터
  ├ 수집: 원본 좌표를 data/raw/<단어>/*.npy로 저장
  ├ 학습: 길이 맞춤 → 정규화 → 모델 학습 → models/saved_models/<학습 시각>/
  └ 추론: 정규화 → 최근 30프레임 → 단어 예측 → 텍스트, 음성
```

## 설정

`config.yaml`에서 바꿉니다. 다른 파일을 쓰려면 `python main.py --config other.yaml train`처럼 `--config`를 서브커맨드 앞에 둡니다.

| 항목 | 설명 |
|---|---|
| `mediapipe.use_holistic`, `max_num_hands` | 추출 방식. 바꾸면 기존 데이터와 모델을 쓸 수 없습니다 |
| `data.sequence_length` | 모델에 넣는 프레임 수(기본 30). 바꾸면 다시 학습해야 합니다 |
| `model.type` | `LSTM`, `GRU`, `Transformer` |
| `model.recurrent_dropout` | 0으로 두세요. 0보다 크면 LSTM/GRU가 cuDNN을 쓰지 못해 GPU 학습이 CPU보다 느려집니다 |
| `inference.confidence_threshold` | 이 값 이상일 때만 음성으로 읽습니다(기본 0.7) |
| `inference.camera_id` | 사용할 카메라 번호 |
| `tts.engine` | `pyttsx3`(오프라인) 또는 `gtts`(인터넷 필요, 인식한 단어가 외부 서버로 전송됨) |

## 알려진 한계

- 손이 보이지 않는 프레임도 녹화와 추론에 들어갑니다. 녹화할 때 손이 화면 안에 있는지 확인하세요.
- 웹캠 경로는 프레임마다 첫 번째 점(Holistic은 코, Hands는 첫 손의 손목)을 기준으로 정규화해 손의 이동 경로가 일부 사라집니다. Hands 모드에서는 왼손과 오른손도 구분하지 않습니다.
- 가만히 있거나 학습하지 않은 동작을 해도 학습한 단어 중 하나로 예측합니다.
- 음성이 재생되는 동안 화면이 멈춥니다.

## 프로젝트 구조

```
├── main.py                  # 실행 파일 (collect, train, inference)
├── config.yaml              # 설정
├── src/                     # 수집, 전처리, 모델, 학습, 추론
├── utils/                   # MediaPipe, 시각화, TTS
├── tools/                   # CUDA 설치, GPU 확인, AI Hub 좌표 추출, 데이터 점검
├── tests/                   # 자동 테스트 (python -m pytest)
├── data/raw/                # 수집한 좌표 (커밋 제외)
├── models/                  # 체크포인트와 학습된 모델 (커밋 제외)
├── specs/                   # 요구사항, 설계, 데이터와 모델 규격
├── plan/                    # MVP 계획, 데이터셋 검토와 준비 절차
├── setup_gpu.bat            # Windows GPU 환경 설치
├── requirements.txt         # 수집, 추론, 그 외 환경의 의존성
├── requirements-gpu.txt     # Windows GPU 학습 의존성
├── ROADMAP.md               # 장기 기능 구상
└── TROUBLESHOOTING.md       # 문제 해결
```

## 데이터 출처

MVP 학습에는 AI Hub의 [수어 영상](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=realm&dataSetSn=103) 데이터셋을 사용합니다. 이 데이터는 한국지능정보사회진흥원의 사업결과입니다.

영상, 라벨, 추출한 좌표는 승인 없이 재배포할 수 없어 이 저장소에 포함하지 않습니다. 필요하면 AI Hub에서 직접 신청해 받아야 하며, 절차는 [plan/DATASET_SETUP.md](plan/DATASET_SETUP.md)에 있습니다.
