z

# MediaPipe 수화 인식 시스템

실시간 수화 인식 및 텍스트/음성 변환 시스템

## 프로젝트 구조

```
MediaPipe/
├── data/                      # 데이터셋 저장
│   ├── raw/                   # 원본 영상/이미지
│   ├── processed/             # 전처리된 랜드마크 데이터
│   └── labels/                # 라벨 정보
├── models/                    # 학습된 모델 저장
│   ├── checkpoints/           # 체크포인트
│   └── saved_models/          # 최종 모델
├── src/                       # 소스 코드
│   ├── data_collection.py     # 데이터 수집
│   ├── preprocessing.py       # 전처리 & 정규화
│   ├── model.py              # ML 모델 정의
│   ├── train.py              # 모델 학습
│   └── inference.py          # 실시간 추론
├── utils/                     # 유틸리티 함수
│   ├── mediapipe_utils.py    # MediaPipe 헬퍼
│   ├── visualization.py      # 시각화 함수
│   └── tts_utils.py          # TTS 함수
├── config.yaml               # 설정 파일
├── requirements.txt          # 의존성
└── main.py                   # 메인 실행 파일
```

## 설치 방법

### Windows 로컬 GPU 학습 (NVIDIA)

[uv](https://docs.astral.sh/uv/getting-started/installation/)와 NVIDIA 드라이버가 필요합니다. CUDA나 WSL2는 따로 설치하지 않아도 됩니다.

```bat
setup_gpu.bat
```

프로젝트 폴더 안에 두 환경이 만들어집니다. TensorFlow 2.10(Windows에서 GPU를 직접 지원하는 마지막 버전)과 MediaPipe가 요구하는 protobuf 버전이 달라 하나로 합칠 수 없습니다.

| 환경 | 용도 | 실행 |
|---|---|---|
| `.venv-gpu` | 학습 (TensorFlow 2.10 GPU) | `train_model.bat` |
| `.venv` | 데이터 수집, 추론 (TensorFlow 2.15 CPU) | `collect_data.bat`, `run_inference.bat` |

GPU 인식 확인: `.venv-gpu\Scripts\python.exe tools\check_gpu.py`

`config.yaml`의 `recurrent_dropout`은 0으로 두세요. 0보다 크면 LSTM/GRU가 cuDNN을 쓰지 못해 GPU 학습이 CPU보다 느려집니다.

### 그 외 환경

Python 3.9~3.11이 필요합니다.

```bash
pip install -r requirements.txt
```

## 사용 방법

### 1. 데이터 수집
```bash
python src/data_collection.py --label "안녕하세요" --samples 100
```

### 2. 모델 학습
```bash
python src/train.py --config config.yaml
```

### 3. 실시간 추론
```bash
python main.py
```

## 파이프라인

1. **카메라 입력** → MediaPipe로 영상 캡처
2. **랜드마크 추출** → Hands/Holistic 모델로 좌표 추출
3. **전처리** → 정규화 및 시퀀스 변환
4. **예측** → LSTM/Transformer 모델로 수화 단어 예측
5. **출력** → 텍스트 표시 및 음성 변환

## 기능

- ✅ MediaPipe Hands/Holistic 랜드마크 추출
- ✅ 실시간 수화 인식
- ✅ 시계열 데이터 처리 (LSTM)
- ✅ 텍스트 출력
- ✅ 음성 변환 (TTS)

## 설정

`config.yaml` 파일에서 다음을 설정할 수 있습니다:
- 모델 하이퍼파라미터
- MediaPipe 설정
- 데이터 경로
- TTS 옵션
