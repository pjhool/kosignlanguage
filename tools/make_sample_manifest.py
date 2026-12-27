"""샘플 검증용 목록 파일을 만든다. 규칙은 specs/DATA_SPEC.md 7절에 있다.

data/raw의 AI Hub 샘플(수어자 1명)에서 학습에 쓸 파일과 확인에 쓸 파일을 고른다.
"확인"은 같은 수어자의 같은 동작이므로 오류를 찾는 용도다. 인식 성능이 아니다.

    python tools/make_sample_manifest.py
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

MVP = {1508, 1511, 1514, 1515, 1516}  # 힘, 낚시, 노래, 놀다, 누나
# "동작 없음"으로 쓰는 단어. 예비 단어(1502, 1505, 1510)는 MVP로 바뀔 수 있어 학습에 넣지 않는다
NONE_TRAIN = {1501, 1503, 1504, 1506, 1507, 1509, 1513, 1517, 1518, 1519}
NONE_CHECK = {1502, 1505, 1510, 1512, 1520}
NONE_LABEL = "동작 없음"
FIELDS = ("path", "label", "signer_id", "view", "segment", "use")


def rows_for(word, view):
    """(라벨이 "동작 없음"인가, 구간, 용도) 목록"""
    if word in MVP:
        if view in "FLR":
            yield False, "sign", "train"
        else:
            yield False, "sign", "check"
        if view == "F":
            yield True, "before", "train"
    elif view == "F":
        if word in NONE_TRAIN:
            yield True, "sign", "train"
        elif word in NONE_CHECK:
            yield True, "sign", "check"


def build(raw, signer):
    rows = []
    for meta_path in sorted(Path(raw).glob("*/NIA_SL_WORD*.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["signer_id"] != signer:
            continue
        word = int(re.search(r"WORD(\d+)_", meta_path.name).group(1))
        for none, segment, use in rows_for(word, meta["view"]):
            rows.append({"path": meta_path.with_suffix(".npy").as_posix(),
                         "label": NONE_LABEL if none else meta["label"],
                         "signer_id": signer, "view": meta["view"],
                         "segment": segment, "use": use})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--signer", default="REAL01")
    parser.add_argument("--out", default="data/processed/sample_check.csv")
    args = parser.parse_args()

    rows = build(args.raw, args.signer)
    # MVP 5개 × 5각도 + 준비 장면 5개 + 다른 단어 15개
    if len(rows) != 45:
        sys.exit(f"오류: 샘플 45개가 필요한데 {len(rows)}개입니다. tools/extract_aihub.py를 먼저 실행하세요.")
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    for (use, label), count in sorted(Counter((r["use"], r["label"]) for r in rows).items()):
        print(f"{use} {label}: {count}개")
    print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
