"""data/raw의 AI Hub 샘플을 학습 전에 점검한다. 파일을 읽기만 하고 고치지 않는다. 두 환경에서 실행할 수 있다.

불량 샘플이 있으면 경로와 이유를 출력하고 종료 코드 1을 돌려준다.
수어자가 빠진 단어와 중복 샘플은 알려 주기만 한다.

    python tools/check_dataset.py
    python tools/check_dataset.py --signers 16     # 단어마다 있어야 할 수어자 수
"""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REQUIRED = ("label", "signer_id", "view", "feature_dim", "num_frames", "timestamps_ms", "left_detected",
            "right_detected", "fps", "width", "height", "sign_start_ms", "sign_end_ms")


def inspect(npy, feature_dim, min_detection):
    """샘플 하나의 (메타데이터, 문제 목록)"""
    problems = []
    try:
        x = np.load(npy)
    except (OSError, ValueError, EOFError) as error:
        x = None
        problems.append(f"좌표를 읽을 수 없음: {error}")
    if x is not None:
        if x.ndim != 2 or x.shape[1] != feature_dim:
            problems.append(f"차원이 다름: {x.shape}, 기대 (프레임 수, {feature_dim})")
        if x.size == 0:
            problems.append("빈 샘플")
        elif not np.isfinite(x).all():
            problems.append("숫자가 아닌 값(NaN, 무한대)이 있음")
    try:
        meta = json.loads(npy.with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return None, problems + [f"메타데이터를 읽을 수 없음: {type(error).__name__}"]
    missing = [key for key in REQUIRED if meta.get(key) is None]
    if missing:
        return None, problems + [f"메타데이터 항목 없음: {', '.join(missing)}"]

    if meta["label"] != npy.parent.name:
        problems.append(f"라벨이 폴더 이름과 다름: {meta['label']}")
    frames = meta["num_frames"]
    lengths = {key: len(meta[key]) for key in ("timestamps_ms", "left_detected", "right_detected")}
    if x is not None and x.ndim and len(x) != frames or set(lengths.values()) != {frames}:
        problems.append(f"프레임 수가 맞지 않음: num_frames {frames}, 좌표 {None if x is None else len(x)}, {lengths}")
        return meta, problems

    start, end, times = meta["sign_start_ms"], meta["sign_end_ms"], np.array(meta["timestamps_ms"])
    if (np.diff(times) <= 0).any():
        problems.append("프레임 시각이 순서대로가 아님")
    # 추출할 때와 같이 한 프레임까지는 넘어도 받아들인다
    limit = (frames + 1) / meta["fps"] * 1000
    inside = (times >= start) & (times <= end)
    if not 0 <= start < end <= limit or not inside.any():
        problems.append(f"동작 구간이 비정상: {start}~{end}ms, 영상 {frames / meta['fps'] * 1000:.0f}ms")
        return meta, problems
    # 한 손 단어가 있으므로 어느 한 손이라도 검출되면 센다
    hands = np.array(meta["left_detected"], bool) | np.array(meta["right_detected"], bool)
    rate = hands[inside].mean()
    if rate < min_detection:
        problems.append(f"동작 구간의 손 검출률 {rate:.0%} (기준 {min_detection:.0%})")
    return meta, problems


def check(root, feature_dim=225, min_detection=0.8, signers=None):
    """폴더 전체를 점검한다."""
    bad, notes, samples, contents = {}, [], [], defaultdict(list)
    root = Path(root)
    for npy in sorted(root.glob("*/*.npy")):
        meta, problems = inspect(npy, feature_dim, min_detection)
        name = npy.relative_to(root).as_posix()
        if problems:
            bad[name] = problems
        if meta:
            samples.append((meta["label"], meta["signer_id"], meta["view"], name))
        contents[hashlib.sha256(npy.read_bytes()).hexdigest()].append(name)
    for path in sorted(root.glob("*/*.json")):
        if not path.with_suffix(".npy").exists():
            bad[path.relative_to(root).as_posix()] = ["좌표 파일(.npy)이 없음"]

    everyone = {s[1] for s in samples}
    by_word = defaultdict(set)
    for label, signer, _, _ in samples:
        by_word[label].add(signer)
    for label, present in sorted(by_word.items()):
        if everyone - present:
            notes.append(f"수어자가 빠진 단어: {label} - {', '.join(sorted(everyone - present))}")
        elif signers and len(present) < signers:
            notes.append(f"수어자가 부족한 단어: {label} - {len(present)}/{signers}명")
    same_key = defaultdict(list)
    for label, signer, view, name in samples:
        same_key[label, signer, view].append(name)
    for names in same_key.values():
        if len(names) > 1:
            notes.append(f"단어, 수어자, 각도가 같은 샘플: {', '.join(names)}")
    for names in contents.values():
        if len(names) > 1:
            notes.append(f"내용이 같은 파일: {', '.join(names)}")
    return samples, bad, notes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/raw")
    parser.add_argument("--feature-dim", type=int, default=225)
    parser.add_argument("--min-detection", type=float, default=0.8)
    parser.add_argument("--signers", type=int, help="단어마다 있어야 할 수어자 수")
    args = parser.parse_args()

    samples, bad, notes = check(args.data, args.feature_dim, args.min_detection, args.signers)
    if not samples and not bad:
        sys.exit(f"샘플이 없습니다: {args.data}")
    views = sorted({s[2] for s in samples})
    print("단어: 수어자 수, 각도별 샘플 수")
    for label in sorted({s[0] for s in samples}):
        mine = [s for s in samples if s[0] == label]
        count = Counter(s[2] for s in mine)
        print(f"  {label}: {len({s[1] for s in mine})}명, " + ", ".join(f"{v} {count[v]}" for v in views))
    print("수어자별 샘플 수: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(s[1] for s in samples).items())))
    for note in notes:
        print(f"[확인] {note}")
    for name, problems in bad.items():
        print(f"[불량] {name}: {'; '.join(problems)}")
    print(f"샘플 {len(samples)}개, 불량 {len(bad)}개, 확인할 것 {len(notes)}개")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
