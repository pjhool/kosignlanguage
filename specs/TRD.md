# 기술 설계 (TRD)

> 버전: 0.1 (초안) · 최종 수정일: 2026-12-25

## 1. 구조

하나의 Python 프로젝트이고 서버와 데이터베이스는 없다. 단계 사이의 데이터는 파일로 전달한다.

```mermaid
flowchart LR
    CAM[웹캠] --> MP[MediaPipeHandler<br/>랜드마크 추출]
    MP -->|수집| COL[DataCollector]
    COL --> RAW[(data/raw/단어/*.npy)]
    RAW --> TR[SignLanguageTrainer]
    PRE[LandmarkPreprocessor<br/>정규화] --> TR
    PRE --> INF
    TR --> ART[(models/saved_models)]
    ART --> INF[SignLanguageInference]
    MP -->|추론| INF
    INF --> VIEW[화면 표시]
    INF --> TTS[TTSHandler]
```

| 구성 요소 | 파일 | 역할 |
|---|---|---|
| 진입점 | `main.py` | `collect`, `train`, `inference` 실행 |
| 수집 | `src/data_collection.py` | 녹화와 저장 |
| 전처리 | `src/preprocessing.py` | 정규화 |
| 모델 | `src/model.py` | LSTM, GRU, Transformer 정의 |
| 학습 | `src/train.py` | 불러오기, 분할, 학습, 평가, 저장 |
| 구간 찾기 | `src/segmenter.py` | 실시간 좌표에서 동작의 시작과 끝 판정 |
| 추론 | `src/inference.py` | 버퍼, 예측, 확정, 출력 |
| 공용 | `utils/` | MediaPipe, 화면, 음성 |

## 2. 실행 환경

학습과 추론의 Python 환경이 다르다. TensorFlow 2.10과 MediaPipe가 요구하는 protobuf 버전이 달라 하나로 합칠 수 없다.

| 항목 | `.venv-gpu` | `.venv` |
|---|---|---|
| 용도 | 학습 | 수집, 추론 |
| Python | 3.10 | 3.10 |
| TensorFlow | 2.10.1 (GPU, CUDA 11.2, cuDNN 8.1) | 2.15.0 (CPU) |
| NumPy | 1.23.5 | 1.24.3 |
| scikit-learn | 1.3.2 | 1.3.2 |
| MediaPipe | 없음 | 0.10.21 |
| 음성 | 없음 | pyttsx3 2.90, gTTS 2.4.0, pygame 2.6.1 |

개발 PC의 GPU는 GTX 1060 6GB다.

### 지켜야 할 제약

1. 학습 경로의 코드에서 MediaPipe와 음성 모듈을 import하지 않는다.
2. 모델은 `.h5`로 저장한다. TensorFlow 2.10은 `.keras`를 지원하지 않는다.
3. 두 환경의 scikit-learn 버전을 같게 유지한다. 라벨 인코더를 pickle로 주고받기 때문이다.
4. 사용자 정의 레이어는 `register_keras_serializable`로 등록하고 `get_config`를 구현한다.
5. `model.recurrent_dropout`은 0으로 둔다. 0보다 크면 cuDNN을 쓰지 못한다. 개발 PC에서 에폭당 0.45초가 6.34초로 늘었다.
6. pickle 파일은 열 때 코드를 실행할 수 있다. 직접 학습한 결과물만 불러온다.

## 3. 처리 흐름

### 3.1 추론: 웹캠 녹화로 학습한 모델 [현재]

```mermaid
sequenceDiagram
    participant C as 웹캠
    participant I as SignLanguageInference
    participant M as MediaPipe
    participant K as 모델
    participant T as TTS
    loop 매 프레임
        C->>I: 프레임
        I->>M: 랜드마크 추출
        M-->>I: 벡터 (미검출이면 0)
        I->>I: 정규화 후 버퍼에 추가
        opt 버퍼가 30프레임
            I->>K: 예측
            K-->>I: 단어별 확률
            opt 신뢰도 0.7 이상이고 새 단어이거나 2초 경과
                I->>T: 단어 읽기
                T-->>I: 재생 완료 (이때까지 화면 멈춤)
            end
        end
        I->>I: 화면 표시
    end
```

### 3.2 추론: AI Hub로 학습한 모델 [현재]

```mermaid
stateDiagram-v2
    state "대기" as Idle
    state "동작 중" as Moving
    state "확정" as Confirmed
    state "너무 긴 동작" as Blocked
    state "예측" as Predict
    [*] --> Idle
    Idle --> Moving: 손목이 start_height보다 높음
    Moving --> Predict: 손을 내리거나 손이 사라진 채 end_ms 경과
    Moving --> Idle: 구간이 min_ms보다 짧음
    Moving --> Blocked: max_ms 초과
    Blocked --> Idle: 손을 내리거나 손이 사라진 채 end_ms 경과
    Predict --> Confirmed: 등록된 단어이고 신뢰도 기준 이상
    Predict --> Idle: "동작 없음"이거나 신뢰도 부족
    Confirmed --> Idle: 한 번 출력
```

- 동작이 끝난 뒤 구간 전체를 학습과 같은 함수(`prepare_sequence`)로 처리해 **한 번만 예측**한다. 처음 제안한 "같은 단어 연속 N회"는 쓰지 않는다. 모델이 동작 전체를 학습했으므로 동작 도중의 예측은 믿을 수 없다.
- 단어는 `확정` 상태에 들어갈 때 한 번만 출력한다. "동작 없음" 클래스는 확정하지 않는다.
- 높이는 어깨 가운데에서 더 높이 든 손목까지의 세로 거리를 어깨너비로 나눈 값이다. 팔을 내리면 약 1.4다. 기준은 `config.yaml`의 `inference.segmentation`에 있다.
- 단어 사이에 손을 내리지 않으면 한 구간이 된다. 앉아서 손을 책상에 올려 두는 자세 등은 웹캠으로 확인해야 한다.
- **[목표]** 음성은 별도 작업 스레드와 큐로 처리한다. pyttsx3 엔진은 그 스레드 안에서 만들고 사용한다. 재생이 밀리면 오래된 단어를 버린다.
- 이 상태 전이는 카메라와 모델 없이 테스트할 수 있도록 별도 클래스(`SignSegmenter`, `SignRecognizer`)로 만들었다.

찾은 구간과 형태소 구간의 차이 (2026-12-27, 샘플 100개, 수어자 1명, `tools/check_segments.py`). 음수는 형태소 구간보다 이르다는 뜻이다. 기준값도 같은 샘플로 골랐으므로 다른 수어자의 영상으로 다시 확인해야 한다.

| 입력 | 구간을 하나만 찾은 샘플 | 시작 차이 중앙값 (5~95%) | 끝 차이 중앙값 (5~95%) |
|---|---|---|---|
| 30 FPS | 100/100 | -171ms (-414 ~ 80) | -25ms (-275 ~ 184) |
| 15 FPS (한 프레임씩 건너뜀) | 100/100 | -155ms (-409 ~ 80) | -43ms (-275 ~ 169) |

학습에도 형태소 구간 대신 이 방법으로 찾은 구간을 쓴다(`--boundaries`, 기본 `detected`). 학습과 추론의 구간이 다르면 학습한 영상도 틀리기 때문이다. 아래는 시드 5개로 학습한 모델에 찾은 구간(30 FPS)을 넣은 결과다. 수어자 1명의 샘플이며 인식 정확도가 아니다.

| 학습에 쓴 구간 | 학습한 단어 영상 15개 | 상하 각도 10개 | 처음 보는 단어 5개를 거부 |
|---|---|---|---|
| 형태소 구간 | 모두 12개 | 2 ~ 6개 | 2 ~ 4개 |
| 찾은 구간 | 모두 15개 | 4 ~ 5개 | 3 ~ 4개 |

### 3.3 수집과 추론의 속도 차이

시퀀스를 시간이 아닌 **프레임 수**로 자르기 때문에, 처리 속도가 달라지면 30프레임에 담기는 동작의 길이도 달라진다. 30 FPS에서는 1초, 15 FPS에서는 2초다. 추론에는 수집에 없는 예측 과정이 있어 더 느릴 수 있다.

수집할 때 프레임별 시각을 저장하고, 학습과 추론에서 같은 시간 간격으로 다시 샘플링한다. **[목표]** 첫 모델에서는 두 과정의 FPS를 측정해 차이가 큰지 먼저 확인한다.

## 4. 변경 계획

| 순서 | 변경 | 대상 | 요구사항 |
|---|---|---|---|
| 1 | 검출 여부를 추출 결과와 함께 반환 | `utils/mediapipe_utils.py`, 호출부 | FR-002 |
| 2 | 수어자 ID 입력과 메타데이터 저장 | `src/data_collection.py`, `main.py` | FR-003 |
| 3 | 데이터 점검 명령 | 새 모듈 | FR-004 |
| 4 | 전처리를 시퀀스 단위 함수 하나로 통합 | `src/preprocessing.py`, 학습, 추론 | FR-005 |
| 5 | 수어자 분리 평가와 결과 저장 | `src/train.py` | FR-007, FR-008 |
| 6 | 확정 로직 분리, 음성 비동기화 | `src/inference.py`, `utils/tts_utils.py` | FR-009 ~ FR-012 |

1번과 2번은 실제 데이터를 수집하기 전에 끝낸다. 4번은 원본 좌표가 남아 있으므로 수집한 뒤에 바꿔도 된다.

`src/train.py`의 `main()`과 `main.py`의 `train_mode()`는 같은 절차가 중복되어 있다. 5번을 할 때 하나로 합친다.

## 5. Docker

`docker-compose.yml`은 Linux의 카메라와 화면 장치를 전제로 하므로 Windows 개발 PC에서는 쓰지 않는다. `Dockerfile.gpu`가 설치하는 `tensorflow-gpu==2.15.0`은 PyPI에 없어 빌드되지 않는다. 기준 환경은 2절의 로컬 환경이며, Docker 지원을 유지할지는 정해지지 않았다.

## 6. 이후 검토: 문장 번역

`papers/2404.00925v1.pdf`([SignLLM](https://arxiv.org/abs/2404.00925))은 수화 영상을 이산 토큰으로 바꾸고, 학습된 LLM을 고정한 채 문장으로 번역하는 방법이다. 이 방법은 단어 단위 표시(gloss) 없이 학습하지만 **수화 영상과 문장이 짝지어진 데이터**가 필요하다. 현재의 단어별 샘플로는 학습할 수 없으므로, 단어 인식의 확장이 아니라 별도 과제로 다룬다.
