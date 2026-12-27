"""추출한 전체 길이 좌표에서 동작 구간을 찾아 AI Hub의 형태소 구간과 비교한다. 데이터는 읽기만 한다.

    python tools/check_segments.py
    python tools/check_segments.py --step 2      # 프레임을 건너뛰어 낮은 FPS를 흉내 낸다
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import yaml

from src.segmenter import SignSegmenter
from src.sequence import load_raw


def find_segments(sample, params, step=1):
    """샘플 하나를 실시간처럼 프레임 순서대로 넣어 찾은 (시작, 끝) 목록"""
    segmenter, found = SignSegmenter(params), []
    for i in range(0, len(sample["landmarks"]), step):
        segment = segmenter.update(sample["timestamps_ms"][i], sample["landmarks"][i],
                                   sample["left_detected"][i], sample["right_detected"][i],
                                   sample["width"], sample["height"])
        if segment:
            found.append((segment["start_ms"], segment["end_ms"]))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/raw")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--step", type=int, default=1)
    args = parser.parse_args()
    params = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))["inference"]["segmentation"]

    paths = [p for p in sorted(Path(args.data).glob("*/*.npy")) if p.with_suffix(".json").exists()]
    if not paths:
        sys.exit(f"메타데이터가 있는 좌표를 찾을 수 없습니다: {args.data}")
    gaps = []
    for path in paths:
        sample = load_raw(path)
        found = find_segments(sample, params, args.step)
        if len(found) == 1:
            gaps.append((found[0][0] - sample["start_ms"], found[0][1] - sample["end_ms"]))
        else:
            print(f"구간 {len(found)}개: {path}")
    print(f"샘플 {len(paths)}개 중 구간을 하나만 찾은 샘플 {len(gaps)}개")
    if gaps:
        for name, values in zip(("시작", "끝"), np.array(gaps).T):
            low, middle, high = np.percentile(values, [5, 50, 95])
            print(f"{name} 차이(ms, 음수면 형태소 구간보다 이름): 중앙값 {middle:.0f}, 5~95% {low:.0f} ~ {high:.0f}")


if __name__ == "__main__":
    main()
