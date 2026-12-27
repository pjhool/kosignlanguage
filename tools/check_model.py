"""학습 환경에서 저장한 모델이 이 환경에서도 같은 예측을 내는지 확인한다. 추론 환경(.venv)에서 실행한다.

    python tools/check_model.py --model-dir models/saved_models/sample_check
"""

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import tensorflow as tf

import src.model  # noqa: F401  사용자 정의 레이어 등록
from src.sequence import load_sample


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", default="models/saved_models/sample_check")
    parser.add_argument("--tolerance", type=float, default=1e-4)
    args = parser.parse_args()

    folder = Path(args.model_dir)
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    with open(meta["manifest"], encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    X = np.stack([load_sample(r["path"], r["segment"], meta["sequence_length"], meta["normalization"])
                  for r in rows])
    model = tf.keras.models.load_model(folder / "sign_language_model.h5")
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
