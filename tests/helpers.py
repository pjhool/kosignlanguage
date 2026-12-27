"""테스트용 합성 데이터. AI Hub 데이터는 테스트 파일로 쓰지 않는다."""

import json
from pathlib import Path

import numpy as np


def make(frames=60, fps=30, direction=1, hands=("left", "right"), width=1920, height=1080, raised_ms=None):
    """
    몸은 고정하고 손이 옆으로 움직이는 동작. 화면 크기와 무관하게 실제 모양이 같다.
    raised_ms=(시작, 끝)을 주면 그동안만 손목을 어깨 높이로 들고 나머지는 내린다.
    """
    rng = np.random.default_rng(0)
    pose, left, right = rng.uniform(-.2, .2, (33, 3)), rng.uniform(-.05, .05, (21, 3)), rng.uniform(-.05, .05, (21, 3))
    pose[11], pose[12] = (.15, -.1, 0), (-.15, -.1, 0)
    times = np.arange(frames) * 1000 / fps
    out = np.zeros((frames, 75, 3))
    out[:, :33] = pose
    if raised_ms:
        up = (times >= raised_ms[0]) & (times <= raised_ms[1])
        out[:, 15:17, 1] = np.where(up, -.1, .4)[:, None]
    move = np.zeros((frames, 1, 3))
    move[:, 0, 0] = direction * times / 1000 * .1
    if "left" in hands:
        out[:, 33:54] = left + move
    if "right" in hands:
        out[:, 54:] = right + move
    used = np.r_[np.ones(33), np.full(21, "left" in hands), np.full(21, "right" in hands)].astype(bool)
    # 화면 높이 단위에서 MediaPipe 좌표(가로와 세로로 각각 나눈 값)로 바꾼다
    out[:, :, [0, 2]] *= height / width
    out[:, used] += .5
    return dict(landmarks=out.reshape(frames, -1), timestamps_ms=times,
                left_detected=np.full(frames, "left" in hands),
                right_detected=np.full(frames, "right" in hands),
                start_ms=300, end_ms=1500, width=width, height=height)


def write_sample(root, label="힘", signer="REAL01", view="F", word=1508, change=None, **options):
    """추출 스크립트와 같은 형식으로 저장한다. change로 메타데이터를 바꿔 불량 샘플을 만든다."""
    data = make(**options)
    meta = {k: np.asarray(data[k]).tolist() for k in ("timestamps_ms", "left_detected", "right_detected")}
    meta.update(label=label, signer_id=signer, view=view, feature_dim=225, num_frames=len(data["landmarks"]),
                fps=options.get("fps", 30), width=data["width"], height=data["height"],
                sign_start_ms=data["start_ms"], sign_end_ms=data["end_ms"])
    meta.update(change or {})
    npy = Path(root) / label / f"NIA_SL_WORD{word}_{signer}_{view}.npy"
    npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(npy, data["landmarks"].astype(np.float32))
    npy.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return npy
