# MediaPipe 수화 인식 시스템

웹캠 영상에서 MediaPipe로 손 랜드마크를 추출하고, 시계열 모델(LSTM/GRU/Transformer)로 수화 **단어**를 분류해 텍스트와 음성으로 출력하는 Python 프로젝트입니다. 정해진 단어를 인식하는 프로그램이며, 문장 인식이나 번역은 하지 않습니다.

## 현재 상태

AI Hub 샘플 영상으로 좌표 추출, 학습, 추론 환경에서의 모델 확인까지 이어지는 것을 확인했습니다. 다만 **실제로 쓸 수 있는 모델과 정확도 결과는 아직 없습니다.** 샘플은 수어자 1명이 단어마다 한 번 한 동작이라 다른 사람의 동작을 얼마나 맞히는지 알 수 없습니다. AI Hub로 학습한 모델을 실시간 추론에 연결했지만 웹캠으로는 아직 시험하지 않았습니다. 저장소에는 데이터와 모델이 들어 있지 않습니다.

지금은 단어 5개(힘, 낚시, 노래, 놀다, 누나)를 인식하는 MVP를 준비하고 있습니다. 학습에는 AI Hub 데이터만 사용하며, 웹캠 관련 작업은 잠시 미루고 영상 학습을 먼저 진행합니다.

| 단계 | 내용 | 상태 |
|---|---|---|
| 준비 | Windows GPU 학습 환경, 추출 방식 확정(MediaPipe Holistic) | 완료 |
| 1단계 | AI Hub 샘플로 추출, 점검, 학습, 모델 확인 | 완료 |
| 1단계 | 영상 파일로 실시간 인식 경로 시험 | 예정 |
| 2단계 | 단어 5개의 전체 영상으로 다시 학습하고, 학습에 없는 사람에 대한 정확도 측정 | 예정 (영상 다운로드 필요) |
| MVP 완성 | 웹캠 시험, 오인식과 화면 멈춤 개선 | 웹캠 시험은 보류 |

진행 상황은 [GitHub 이슈](https://github.com/pjhool/kosignlanguage/issues)에서 볼 수 있습니다. 자세한 계획은 [plan/](plan/README.md)에, 요구사항과 설계는 [specs/](specs/README.md)에 있습니다. 두 문서 모두 초안이고 일정은 확정되지 않았습니다.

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

모든 명령은 저장소 루트에서 실행합니다. 학습 방법은 두 가지이며 데이터와 모델을 서로 바꿔 쓸 수 없습니다.

| 방법 | 데이터 | 실시간 추론 |
|---|---|---|
| A. AI Hub 영상 | 내려받은 영상에서 좌표 추출 | 동작이 끝날 때 한 번 예측. 웹캠 시험 전 |
| B. 웹캠 녹화 | 직접 녹화 | 사용 가능 |

### A. AI Hub 영상으로 학습

먼저 AI Hub에서 데이터를 받아야 합니다([데이터 출처](#데이터-출처)). 아래는 수어자 1명, 단어 20개의 샘플을 `dataset_sample/`에 둔 경우입니다. 이 폴더에는 단어 이름과 동작 구간이 든 `01_real_word_morpheme.zip`도 있어야 합니다. 명령은 `setup_gpu.bat`으로 설치한 Windows 기준입니다.

1. 영상에서 좌표를 추출합니다. 중단해도 다시 실행하면 이어서 처리합니다.

   ```bat
   .venv\Scripts\python.exe tools\extract_aihub.py --videos dataset_sample --words 1501-1520 --workers 3
   ```

2. 불량 샘플을 점검합니다. 데이터는 읽기만 합니다.

   ```bat
   .venv\Scripts\python.exe tools\check_dataset.py
   ```

3. 학습용과 확인용 샘플 목록을 만듭니다.

   ```bat
   .venv\Scripts\python.exe tools\make_sample_manifest.py
   ```

   1521번 이후의 단어도 추출했다면 `--extra-none`을 붙입니다. "동작 없음"에 더해져 모르는 단어를 단어로 잘못 출력하는 일이 줄어듭니다. 이때는 4번에서 `data/processed/sample_check_extra.csv`를 지정합니다.

4. 학습합니다. 실시간 추론과 같은 방법으로 찾은 동작 구간을 씁니다. `--boundaries label`을 붙이면 AI Hub 라벨의 구간을 쓰고, `--no-augment`를 붙이면 데이터 증강을 끕니다.

   ```bat
   .venv-gpu\Scripts\python.exe main.py train --manifest data/processed/sample_check.csv
   ```

5. 추론 환경에서도 예측이 같은지 확인합니다.

   ```bat
   .venv\Scripts\python.exe tools\check_model.py
   ```

4번이 출력하는 점수는 라벨이나 전처리의 오류를 찾기 위한 것이며 인식 정확도가 아닙니다.

### B. 웹캠으로 녹화해 학습

Windows에서는 `.bat` 파일을 쓰는 것이 가장 간단합니다. 아래 명령을 직접 실행할 때는 `python`을 수집과 추론은 `.venv\Scripts\python.exe`, 학습은 `.venv-gpu\Scripts\python.exe`로 바꿉니다.

#### 1. 데이터 수집

```bash
python main.py collect --label "안녕하세요" --samples 100 --frames 30
```

SPACE로 녹화를 시작하고 정지하며, Q로 종료합니다. 좌표가 `data/raw/<단어>/*.npy`로 저장되고 **폴더 이름이 곧 라벨**이 됩니다. 단어마다 반복해 두 단어 이상 모읍니다.

#### 2. 모델 학습

```bash
python main.py train --data data/raw
```

`data/raw`에 AI Hub 좌표가 있으면 학습이 멈춥니다. 이때는 수집에 `--output data/raw/webcam`, 학습에 `--data data/raw/webcam`을 지정해 폴더를 나눕니다. `.bat` 파일은 `data/raw`만 사용합니다.

#### 3. 실시간 추론

```bash
python main.py inference
```

| 키 | 동작 |
|---|---|
| Q | 종료 |
| S | 음성 출력 켜기/끄기 |
| R | 시퀀스 버퍼 리셋 |

가장 최근에 학습한 모델을 씁니다. 다른 모델은 `--model <모델 파일 경로>`로 지정합니다.

### 학습 결과물

학습할 때마다 `models/saved_models/<학습 시각>/`에 새로 저장하므로 이전 모델이 남습니다. 모델, 라벨, 학습 설정(`metadata.json`)을 함께 읽으므로 옮길 때는 폴더째 옮깁니다. 모델과 현재 설정이 다르면 추론은 다른 항목을 알리고 시작하지 않습니다.

문제가 생기면 [TROUBLESHOOTING.md](TROUBLESHOOTING.md)를 참고하세요.

### 자동 테스트

카메라와 실제 데이터 없이 합성 데이터로 실행합니다. 학습 환경에는 MediaPipe가 없어 추출과 추론 테스트를 건너뜁니다.

```bat
.venv\Scripts\python.exe -m pytest
.venv-gpu\Scripts\python.exe -m pytest
```

이전에 설치한 환경에 pytest가 없으면 `setup_gpu.bat`을 다시 실행합니다.

### Docker

`docker-compose.yml`은 카메라, 소리, 화면 장치를 연결하므로 Linux 호스트가 필요합니다. GPU용 이미지(`Dockerfile.gpu`)는 현재 빌드되지 않습니다.

```bash
docker-compose --profile training up trainer
docker-compose --profile inference up inference
```

## 동작 방식

```
AI Hub 영상 → MediaPipe Holistic → 전체 길이 좌표와 메타데이터 (data/raw/)
  └ 학습: 동작 구간을 30프레임으로 맞춤 → 시퀀스 단위 정규화 → 증강 → 모델 학습

카메라 → MediaPipe Holistic → 프레임당 1차원 벡터
  ├ 수집: 원본 좌표를 data/raw/<단어>/*.npy로 저장
  ├ 학습: 앞 30프레임 → 프레임마다 정규화 → 모델 학습
  ├ 추론 (웹캠 녹화 모델): 프레임마다 정규화 → 최근 30프레임 → 단어 예측 → 텍스트, 음성
  └ 추론 (AI Hub 모델): 동작의 시작과 끝 찾기 → 학습과 같은 전처리 → 동작마다 한 번 예측 → 텍스트, 음성
```

## 모델 구조

AI Hub 샘플로 학습한 현재 모델입니다. 기본 설정(`model.type: "LSTM"`)으로 만들며 파라미터는 모두 331,142개입니다.

```mermaid
flowchart TD
    P["몸 자세<br/>33점 × 3 = 99"] --> I
    L["왼손<br/>21점 × 3 = 63"] --> I
    R["오른손<br/>21점 × 3 = 63"] --> I
    F["손 검출 여부<br/>왼손, 오른손 = 2"] --> I
    I["입력<br/>30프레임 × 227"] --> A["LSTM 128<br/>출력 30 × 128<br/>파라미터 182,272"]
    A --> B["LSTM 128<br/>마지막 출력 128<br/>파라미터 131,584"]
    B --> C["Dense 128, ReLU<br/>파라미터 16,512"]
    C --> D["Dropout 0.3"]
    D --> E["Dense 6, Softmax<br/>파라미터 774"]
    E --> O["분류별 확률<br/>힘, 낚시, 노래, 놀다, 누나, 동작 없음"]
```

- 두 LSTM 층은 학습할 때 입력에도 Dropout 0.3을 적용합니다.
- 웹캠 녹화로 학습하면 손 검출 여부가 빠져 입력이 30 × 225가 되고, 출력은 녹화한 단어 수가 됩니다.
- 층 수와 크기는 `config.yaml`의 `model`에서 바꿉니다. `GRU`를 고르면 LSTM 층이 GRU로 바뀌고, `Transformer`는 구조가 다릅니다([src/model.py](src/model.py)).

## 설정

`config.yaml`에서 바꿉니다. 다른 파일을 쓰려면 `python main.py --config other.yaml train`처럼 `--config`를 서브커맨드 앞에 둡니다.

| 항목 | 설명 |
|---|---|
| `mediapipe.use_holistic` | 추출 방식. 기본 `true`(Holistic). 바꾸면 기존 데이터와 모델을 쓸 수 없습니다 |
| `data.sequence_length` | 모델에 넣는 프레임 수(기본 30). 바꾸면 다시 학습해야 합니다 |
| `model.type` | `LSTM`, `GRU`, `Transformer` |
| `model.recurrent_dropout` | 0으로 두세요. 0보다 크면 LSTM/GRU가 cuDNN을 쓰지 못해 GPU 학습이 CPU보다 느려집니다 |
| `training.augmentation` | 데이터 증강의 사용 여부와 강도. AI Hub 학습에만 적용됩니다 |
| `inference.confidence_threshold` | 이 값 이상일 때만 음성으로 읽습니다(기본 0.7) |
| `inference.segmentation` | 동작의 시작과 끝을 판정하는 손목 높이와 시간. AI Hub 모델에만 적용됩니다 |
| `inference.camera_id` | 사용할 카메라 번호 |
| `tts.engine` | `pyttsx3`(오프라인) 또는 `gtts`(인터넷 필요, 인식한 단어가 외부 서버로 전송됨) |

## 알려진 한계

- AI Hub로 학습한 모델은 손목을 들면 동작의 시작, 내리거나 손이 사라지면 끝으로 봅니다. 단어 사이에 손을 내리지 않으면 한 동작으로 처리하므로 이어지는 문장은 인식하지 못합니다.
- 샘플로 학습한 모델은 학습하지 않은 각도의 영상을 절반 이하로 맞히고, 처음 보는 단어도 절반 이상 학습한 단어로 예측합니다.
- 웹캠 경로에서는 손이 보이지 않는 프레임도 녹화와 추론에 들어갑니다. 녹화할 때 손이 화면 안에 있는지 확인하세요.
- 웹캠 경로는 프레임마다 첫 번째 점(Holistic은 코, Hands는 첫 손의 손목)을 기준으로 정규화해 손의 이동 경로가 일부 사라집니다. Hands 모드에서는 왼손과 오른손도 구분하지 않습니다.
- 웹캠 추론은 가만히 있거나 학습하지 않은 동작을 해도 학습한 단어 중 하나로 예측합니다.
- 음성이 재생되는 동안 화면이 멈춥니다.

## 프로젝트 구조

```
├── main.py                  # 실행 파일 (collect, train, inference)
├── config.yaml              # 설정
├── src/                     # 수집, 전처리, 모델, 학습, 추론
├── utils/                   # MediaPipe, 시각화, TTS
├── tools/                   # CUDA 설치, GPU 확인, AI Hub 좌표 추출, 데이터 점검
├── tests/                   # 자동 테스트 (python -m pytest)
├── data/raw/                # 추출하거나 녹화한 좌표 (커밋 제외)
├── data/processed/          # 샘플 목록, 추출 실패 목록 (커밋 제외)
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
