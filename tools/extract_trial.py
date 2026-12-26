"""AI Hub 샘플 영상으로 MediaPipe 추출 시험을 한다.

영상마다 해상도, FPS, 프레임 수, 손 검출률, 처리 속도를 측정한다.
결과는 dataset_sample/_trial/ 에만 저장한다(.gitignore 대상).

    python tools/extract_trial.py                          # Holistic, 전체 영상
    python tools/extract_trial.py --limit 1                # 각도마다 1개만 (동작 확인용)
    python tools/extract_trial.py --mode hands --views F   # Hands, 정면만
"""

import argparse
import csv
import json
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

NAME = re.compile(r"NIA_SL_(WORD\d+)_(REAL\d+)_([FLRUD])$")
VIEWS = "FLRUD"
SHOULDERS, HIPS, WRISTS = (11, 12), (23, 24), (15, 16)  # 왼쪽, 오른쪽


def points(landmarks, count):
    if landmarks is None:
        return np.full((count, 3), np.nan, np.float32)
    return np.array([(p.x, p.y, p.z) for p in landmarks.landmark], np.float32)


def extract(path, mode, complexity):
    """영상 하나를 처리해 메타 정보, 좌표, 소요 시간을 돌려준다."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("영상을 열 수 없습니다")
    meta = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": round(cap.get(cv2.CAP_PROP_FPS), 3),
    }
    pose, left, right = [], [], []
    decode_s = infer_s = 0.0
    common = dict(model_complexity=complexity,
                  min_detection_confidence=0.5, min_tracking_confidence=0.5)
    # 영상마다 새로 만들어 이전 영상의 추적 상태가 남지 않게 한다
    if mode == "holistic":
        model = mp.solutions.holistic.Holistic(**common)
    else:
        model = mp.solutions.hands.Hands(max_num_hands=2, **common)
    with model:
        while True:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            t1 = time.perf_counter()
            decode_s += t1 - t0
            if not ok:
                break
            result = model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            infer_s += time.perf_counter() - t1
            if mode == "holistic":
                pose.append(points(result.pose_landmarks, 33))
                left.append(points(result.left_hand_landmarks, 21))
                right.append(points(result.right_hand_landmarks, 21))
            else:
                hands = result.multi_hand_landmarks or []
                pose.append(points(None, 33))
                left.append(points(hands[0] if len(hands) > 0 else None, 21))
                right.append(points(hands[1] if len(hands) > 1 else None, 21))
    cap.release()
    if not pose:
        raise RuntimeError("읽은 프레임이 없습니다")
    meta.update(decode_s=decode_s, infer_s=infer_s)
    return meta, np.stack(pose), np.stack(left), np.stack(right)


def raised(pose, side):
    """손목이 어깨와 골반의 중간보다 위에 있는 프레임. 동작 구간의 대용값이다."""
    middle = (pose[:, SHOULDERS, 1].mean(1) + pose[:, HIPS, 1].mean(1)) / 2
    with np.errstate(invalid="ignore"):
        return pose[:, WRISTS[side], 1] < middle


def rate(mask, within=None):
    if within is not None:
        mask = mask[within]
    return round(float(mask.mean()), 4) if len(mask) else None


def read_openpose(folder, frames, width, height):
    """제공된 JSON에서 양손 손목(0번 점)을 0~1 좌표로 읽는다."""
    wrists = np.full((2, frames, 2), np.nan)
    structure = {}
    for path in sorted(folder.glob("*_keypoints.json")):
        index = int(path.stem.split("_")[-2])
        people = json.loads(path.read_text(encoding="utf-8")).get("people") or {}
        if isinstance(people, list):
            people = people[0] if people else {}
        if not structure:
            structure = {k: len(v) for k, v in people.items() if isinstance(v, list)}
        if index >= frames:
            continue
        for side, key in enumerate(("hand_left_keypoints_2d", "hand_right_keypoints_2d")):
            values = people.get(key) or []
            if len(values) >= 3 and (values[0] or values[1]):
                wrists[side, index] = values[0] / width, values[1] / height
    return wrists, structure


def wrist_gap(hand, reference, pose, width, height):
    """손목 거리의 중앙값을 어깨너비로 나눈 값. 비교할 프레임이 없으면 None."""
    scale = np.array([width, height])
    shoulder = np.linalg.norm((pose[:, 11, :2] - pose[:, 12, :2]) * scale, axis=1)
    gap = np.linalg.norm((hand[:, 0, :2] - reference) * scale, axis=1) / shoulder
    gap = gap[np.isfinite(gap)]
    return round(float(np.median(gap)), 3) if len(gap) else None


def analyse(video, root, args, out):
    word, signer, view = NAME.match(video.stem).groups()
    meta, pose, left, right = extract(video, args.mode, args.complexity)
    frames = len(pose)
    hands = [~np.isnan(left[:, 0, 0]), ~np.isnan(right[:, 0, 0])]
    row = {"file": video.stem, "word": word, "signer": signer, "view": view,
           "width": meta["width"], "height": meta["height"], "fps": meta["fps"],
           "frames": frames,
           "decode_ms": round(meta["decode_s"] / frames * 1000, 2),
           "infer_ms": round(meta["infer_s"] / frames * 1000, 2),
           "any_hand": rate(hands[0] | hands[1]),
           "both_hands": rate(hands[0] & hands[1])}
    folders = [p for p in root.glob(f"라벨링데이터/REAL/WORD/*/{video.stem}") if p.is_dir()]
    row["json_count"] = len(list(folders[0].glob("*_keypoints.json"))) if folders else 0
    structure = {}
    if args.mode == "holistic":
        row["pose"] = rate(~np.isnan(pose[:, 0, 0]))
        up = [raised(pose, 0), raised(pose, 1)]
        active = np.flatnonzero(up[0] | up[1])
        row["active_start"] = int(active[0]) if len(active) else None
        row["active_end"] = int(active[-1]) if len(active) else None
        for side, name in enumerate(("left", "right")):
            row[f"{name}_raised_frames"] = int(up[side].sum())
            # 손을 든 프레임 가운데 그 손이 검출된 비율
            row[f"{name}_when_raised"] = rate(hands[side], up[side])
        if folders:
            wrists, structure = read_openpose(folders[0], frames, meta["width"], meta["height"])
            for side, (name, hand) in enumerate((("left", left), ("right", right))):
                row[f"{name}_gap"] = wrist_gap(hand, wrists[side], pose, meta["width"], meta["height"])
                row[f"{name}_gap_swapped"] = wrist_gap(hand, wrists[1 - side], pose, meta["width"], meta["height"])
        np.savez_compressed(out / f"{video.stem}.npz", pose=pose, left=left, right=right)
    return row, structure


def pooled(rows, side):
    """영상별 비율이 아니라 프레임 수로 합산한 검출률."""
    pairs = [(r[f"{side}_when_raised"], r[f"{side}_raised_frames"]) for r in rows
             if r.get(f"{side}_when_raised") is not None]
    total = sum(n for _, n in pairs)
    return round(sum(v * n for v, n in pairs) / total, 4) if total else None


def summarise(rows, structures, failures, seconds, args):
    def median(items, key):
        values = [r[key] for r in items if r.get(key) is not None]
        return round(statistics.median(values), 3) if values else None

    groups = defaultdict(list)
    for r in rows:
        groups[r["view"]].append(r)
    summary = {
        "mode": args.mode, "complexity": args.complexity, "videos": len(rows),
        "failures": failures, "elapsed_s": round(seconds, 1),
        "frames": sum(r["frames"] for r in rows),
        "resolutions": sorted({f"{r['width']}x{r['height']}" for r in rows}),
        "fps": sorted({r["fps"] for r in rows}),
        "json_count_mismatch": [r["file"] for r in rows if r["json_count"] != r["frames"]],
        "json_structure": structures, "views": {},
    }
    for view in VIEWS:
        items = groups.get(view)
        if not items:
            continue
        info = {"videos": len(items)}
        for key in ("decode_ms", "infer_ms", "any_hand", "both_hands", "pose", "active_start",
                    "active_end", "left_gap", "left_gap_swapped", "right_gap", "right_gap_swapped"):
            info[key] = median(items, key)
        if args.mode == "holistic":
            for side in ("left", "right"):
                info[f"{side}_when_raised"] = pooled(items, side)
            # 한 번이라도 의미 있게 든 손(10프레임 이상)이 모두 80% 이상 검출된 영상 수
            info["videos_pass_80"] = sum(
                any(r[f"{s}_raised_frames"] >= 10 for s in ("left", "right")) and
                all(r[f"{s}_when_raised"] >= 0.8 for s in ("left", "right")
                    if r[f"{s}_raised_frames"] >= 10) for r in items)
        summary["views"][view] = info
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="dataset_sample")
    parser.add_argument("--mode", choices=("holistic", "hands"), default="holistic")
    parser.add_argument("--complexity", type=int, default=1)
    parser.add_argument("--views", default=VIEWS)
    parser.add_argument("--limit", type=int, help="각도마다 처리할 영상 수")
    args = parser.parse_args()
    if args.mode == "hands" and args.complexity > 1:
        parser.error("Hands 모드의 complexity는 0 또는 1입니다")

    root = Path(args.root)
    by_view = defaultdict(list)
    for path in sorted(root.glob("원천데이터/REAL/WORD/*/*.mp4")):
        match = NAME.match(path.stem)
        if match and match.group(3) in args.views:
            by_view[match.group(3)].append(path)
    videos = [p for v in VIEWS for p in by_view[v][:args.limit]]
    if not videos:
        sys.exit(f"영상을 찾지 못했습니다: {root}")

    run = f"{args.mode}_c{args.complexity}_{args.views}" + (f"_limit{args.limit}" if args.limit else "")
    out = root / "_trial" / run
    out.mkdir(parents=True, exist_ok=True)
    rows, structures, failures = [], {}, {}
    started = time.perf_counter()
    for number, video in enumerate(videos, 1):
        try:
            row, structure = analyse(video, root, args, out)
        except Exception as error:  # 한 영상의 실패로 전체 시험을 멈추지 않는다
            failures[video.stem] = f"{type(error).__name__}: {error}"
            print(f"[{number}/{len(videos)}] {video.stem} 실패: {error}", flush=True)
            continue
        rows.append(row)
        if structure:
            structures.setdefault(row["view"], structure)
        print(f"[{number}/{len(videos)}] {video.stem} {row['frames']}프레임 "
              f"{row['infer_ms']}ms/프레임 손 검출 {row['any_hand']:.0%}", flush=True)
    if rows:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(out / "videos.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fields)
            writer.writeheader()
            writer.writerows(rows)
    summary = summarise(rows, structures, failures, time.perf_counter() - started, args)
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    (out / "summary.json").write_text(text, encoding="utf-8")
    print(text)
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
