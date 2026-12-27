"""학습 환경에서 저장한 모델이 이 환경에서도 같은 예측을 내는지 확인한다. 추론 환경(.venv)에서 실행한다.

    python tools/check_model.py                                        # 목록 파일로 학습한 가장 최근 모델
    python tools/check_model.py --model-dir models/saved_models/<학습 시각>
"""

import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import tensorflow as tf

import src.model  # noqa: F401  사용자 정의 레이어 등록
from src.artifacts import MODEL_FILE, SEGMENT_PREPROCESSING, latest_model, read_metadata
from src.dataset import dataset_version, load_features, read_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir")
    parser.add_argument("--tolerance", type=float, default=1e-4)
    args = parser.parse_args()

    latest = args.model_dir or latest_model("models/saved_models", set(SEGMENT_PREPROCESSING.values()))
    if not latest:
        sys.exit("목록 파일로 학습한 모델이 없습니다")
    folder = Path(latest) if args.model_dir else Path(latest).parent
    print(f"모델: {folder}")
    meta = read_metadata(folder)
    if not meta or meta.get("preprocessing") not in SEGMENT_PREPROCESSING.values():
        sys.exit("실패: 목록 파일로 학습한 모델이 아니거나 전처리 버전이 다릅니다")
    rows = read_manifest(meta["dataset"])
    if dataset_version(rows) != meta["dataset_version"]:
        sys.exit("실패: 학습한 뒤에 데이터가 바뀌어 비교할 수 없습니다")
    X = load_features(rows, meta["sequence_length"], meta["normalization"],
                      meta.get("segmentation"))  # 기록이 없는 이전 모델은 형태소 구간으로 학습했다
    model = tf.keras.models.load_model(folder / MODEL_FILE)
    with open(folder / "label_encoder.pkl", "rb") as f:
        classes = list(pickle.load(f).classes_)
    if classes != meta["classes"]:
        sys.exit("실패: 라벨 순서가 학습할 때와 다릅니다")
    saved = np.load(folder / "predictions.npz")["probabilities"]
    gap = float(np.abs(model.predict(X, verbose=0) - saved).max())
    print(f"TensorFlow {tf.__version__}, 샘플 {len(X)}개, 예측 차이 최대 {gap:.2e}")
    if gap > args.tolerance:
        sys.exit(f"실패: 허용 범위 {args.tolerance}를 넘었습니다")
    print("성공: 두 환경의 예측이 같습니다")


if __name__ == "__main__":
    main()
