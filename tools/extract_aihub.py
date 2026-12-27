"""AI Hub 단어 영상에서 좌표를 추출해 학습용 형식으로 저장한다. 추론 환경(.venv)에서 실행한다.

영상마다 data/raw/<단어>/<원본 파일 이름>.npy와 같은 이름의 .json을 만든다.
좌표는 자르거나 정규화하지 않는다. 이미 처리한 영상은 건너뛰므로 중단해도 이어서 할 수 있다.

    python tools/extract_aihub.py --videos dataset_sample --words 1501-1520
    python tools/extract_aihub.py --zip F:/aihub_work/training/01_real_word_video.zip \\
        --videos dataset_aihub --words 1508,1511,1514-1516 --views FLR
"""

import argparse
import collections
import json
import os
import re
import shutil
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import yaml

NAME = re.compile(r"NIA_SL_WORD(\d+)_(REAL\d+)_([FLRUD])$")
MORPHEME = re.compile(r"NIA_SL_WORD(\d+)_(REAL\d+)_([FLRUD])_morpheme\.json$")


def parse_words(text):
    """'1508,1514-1516'을 번호 집합으로 바꾼다."""
    words = set()
    for part in text.split(","):
        first, _, last = part.partition("-")
        words.update(range(int(first), int(last or first) + 1))
    return words


def parse_morpheme(data):
    """단어 이름과 동작 구간(ms). 구간이 여러 개면 첫 시작부터 마지막 종료까지다."""
    segments = data.get("data") or []
    names = [a["name"] for s in segments for a in s["attributes"]]
    if not names:
        raise ValueError("형태소 정보가 비어 있습니다")
    return {"label": "+".join(dict.fromkeys(names)),  # 같은 이름이 구간마다 반복될 수 있다
            "start_ms": round(min(s["start"] for s in segments) * 1000),
            "end_ms": round(max(s["end"] for s in segments) * 1000)}


def load_morphemes(zip_paths, words):
    """형태소 zip에서 필요한 단어만 읽는다. 읽지 못한 항목은 이유(str)를 값으로 둔다."""
    entries = {}
    for path in zip_paths:
        with zipfile.ZipFile(path) as archive:
            for member in archive.namelist():
                match = MORPHEME.search(member)
                if not match or int(match.group(1)) not in words:
                    continue
                stem = PurePosixPath(member).name[:-len("_morpheme.json")]
                try:
                    entries[stem] = parse_morpheme(json.loads(archive.read(member).decode("utf-8-sig")))
                except (ValueError, KeyError, TypeError) as error:
                    entries[stem] = f"형태소 오류: {error}"
    # 번호가 같아도 이름이 다른 단어가 있다. 수어자 다수의 이름과 다르면 쓰지 않는다
    votes = collections.defaultdict(collections.Counter)
    for stem, entry in entries.items():
        if isinstance(entry, dict):
            votes[NAME.match(stem).group(1)][entry["label"]] += 1
    for stem, entry in entries.items():
        if isinstance(entry, dict):
            common = votes[NAME.match(stem).group(1)].most_common(1)[0][0]
            if entry["label"] != common:
                entries[stem] = f"단어 이름이 다른 수어자와 다름: {entry['label']} (다수: {common})"
    return entries


def unpack(zip_path, root, words, views):
    """영상 zip에서 필요한 영상만 <root>/원천데이터/REAL/WORD/<수어자>/에 꺼낸다."""
    unpacked = []
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            path = PurePosixPath(info.filename)
            match = NAME.match(path.stem)
            if path.suffix != ".mp4" or not match:
                continue
            word, signer, view = match.groups()
            if int(word) not in words or view not in views:
                continue
            target = root / "원천데이터/REAL/WORD" / signer[-2:] / path.name
            if not target.exists() or target.stat().st_size != info.file_size:
                target.parent.mkdir(parents=True, exist_ok=True)
                partial = target.with_suffix(".part")
                with archive.open(info) as source, open(partial, "wb") as f:
                    shutil.copyfileobj(source, f, 4 << 20)
                os.replace(partial, target)
            unpacked.append(target)
    return unpacked


def is_done(npy):
    """좌표와 메타데이터가 모두 온전한지 확인한다."""
    try:
        meta = json.loads(npy.with_suffix(".json").read_text(encoding="utf-8"))
        shape = np.load(npy, mmap_mode="r").shape
        return shape == (meta["num_frames"], meta["feature_dim"])
    except (OSError, ValueError, KeyError):
        return False


def build_metadata(stem, entry, size, fps, left, right, mediapipe_config, version):
    """데이터 명세 4절과 6절의 항목을 만든다. 구간이 영상을 벗어나면 오류다."""
    _, signer, view = NAME.match(stem).groups()
    frames = len(left)
    duration_ms = frames / fps * 1000
    start, end = entry["start_ms"], entry["end_ms"]
    # 형태소의 시각은 소수 셋째 자리에서 반올림되어 있어 한 프레임까지는 넘어도 받아들인다
    if not 0 <= start < end <= duration_ms + 1000 / fps:
        raise ValueError(f"동작 구간 {start}~{end}ms가 영상 길이 {duration_ms:.0f}ms와 맞지 않습니다")
    return {
        "schema_version": 1, "label": entry["label"], "signer_id": signer, "session_id": None,
        "recorded_at": None, "extracted_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": "holistic", "feature_dim": 225, "num_frames": frames,
        "timestamps_ms": [round(i / fps * 1000) for i in range(frames)],
        "left_detected": left, "right_detected": right,
        "mediapipe": {"version": version, **{k: mediapipe_config[k] for k in (
            "model_complexity", "min_detection_confidence", "min_tracking_confidence")}},
        "source": "aihub", "source_file": stem + ".mp4", "view": view, "fps": fps,
        "width": size[0], "height": size[1], "sign_start_ms": start, "sign_end_ms": end,
    }


def extract(video, npy, entry, config):
    """영상 하나를 처리한다. .json을 마지막에 저장하므로 .json이 있으면 완료된 것이다."""
    import cv2
    import mediapipe
    from utils.mediapipe_utils import MediaPipeHandler

    video, npy = Path(video), Path(npy)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError("영상을 열 수 없습니다")
    size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps, expected = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    coords, left, right = [], [], []
    handler = MediaPipeHandler(config)  # 영상마다 새로 만들어 추적 상태를 초기화한다
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            results, landmarks = handler.process_frame(frame)
            hands = handler.detect_hands(results)
            coords.append(landmarks)
            left.append(hands[0])
            right.append(hands[1])
    finally:
        handler.close()
        cap.release()
    if not coords or len(coords) != expected:
        raise RuntimeError(f"영상을 끝까지 읽지 못했습니다: {len(coords)}/{expected}프레임")
    meta = build_metadata(video.stem, entry, size, fps, left, right,
                          config["mediapipe"], mediapipe.__version__)

    npy.parent.mkdir(parents=True, exist_ok=True)
    partial = npy.with_suffix(".part")
    with open(partial, "wb") as f:
        np.save(f, np.stack(coords).astype(np.float32))
    npy.with_suffix(".json").unlink(missing_ok=True)
    os.replace(partial, npy)
    partial.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    os.replace(partial, npy.with_suffix(".json"))
    return len(coords)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos", required=True, help="영상 폴더. dataset_sample과 같은 구조")
    parser.add_argument("--zip", help="먼저 이 영상 zip에서 필요한 영상만 --videos에 꺼낸다")
    parser.add_argument("--delete-videos", action="store_true",
                        help="--zip에서 꺼낸 영상을 좌표 저장에 성공한 뒤 삭제한다. 기본은 보관")
    parser.add_argument("--morpheme", nargs="+", default=["dataset_sample/01_real_word_morpheme.zip"])
    parser.add_argument("--words", type=parse_words, required=True, help="예: 1508,1511,1514-1516")
    parser.add_argument("--views", default="FLRUD")
    parser.add_argument("--out", default="data/raw")
    parser.add_argument("--failures", default="data/processed/extract_failures.json")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    if args.delete_videos and not args.zip:
        parser.error("--delete-videos는 --zip과 함께 쓴다")

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    config["mediapipe"]["use_holistic"] = True  # AI Hub 좌표는 항상 Holistic으로 만든다 (D-1)
    entries = load_morphemes(args.morpheme, args.words)
    root = Path(args.videos)
    unpacked = set(unpack(args.zip, root, args.words, args.views)) if args.zip else set()

    jobs, failures, done = [], {}, 0
    for video in sorted(root.glob("원천데이터/REAL/WORD/*/*.mp4")):
        match = NAME.match(video.stem)
        if not match or int(match.group(1)) not in args.words or match.group(3) not in args.views:
            continue
        entry = entries.get(video.stem, "형태소 정보가 없습니다")
        if isinstance(entry, str):
            failures[video.stem] = entry
            continue
        npy = Path(args.out) / entry["label"] / f"{video.stem}.npy"
        if is_done(npy):
            done += 1
            if args.delete_videos and video in unpacked:
                video.unlink()
        else:
            jobs.append((video, npy, entry))
    if not jobs and not failures and not done:
        sys.exit(f"영상을 찾지 못했습니다: {root}")
    print(f"처리할 영상 {len(jobs)}개, 이미 처리함 {done}개, 형태소 문제 {len(failures)}개", flush=True)

    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(extract, str(v), str(n), e, config): v for v, n, e in jobs}
        for number, future in enumerate(as_completed(futures), 1):
            video = futures[future]
            try:
                print(f"[{number}/{len(jobs)}] {video.stem} {future.result()}프레임", flush=True)
                if args.delete_videos and video in unpacked:
                    video.unlink()
            except Exception as error:  # 한 영상의 실패로 전체를 멈추지 않는다
                failures[video.stem] = f"{type(error).__name__}: {error}"
                print(f"[{number}/{len(jobs)}] {video.stem} 실패: {error}", flush=True)

    report = Path(args.failures)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"완료. 실패 {len(failures)}개: {report}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
