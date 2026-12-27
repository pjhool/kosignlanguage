"""구간 재샘플링과 정규화 테스트 (TC-006 ~ TC-009). 합성 데이터만 쓰며 두 환경에서 실행한다.

    python -m unittest discover tests
"""

import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.sequence import FEATURE_DIM, LEFT, POSE, RIGHT, load_sample, prepare_sequence


def make(frames=60, fps=30, direction=1, hands=("left", "right"), width=1920, height=1080):
    """몸은 고정하고 손이 옆으로 움직이는 동작. 화면 크기와 무관하게 실제 모양이 같다."""
    rng = np.random.default_rng(0)
    pose, left, right = rng.uniform(-.2, .2, (33, 3)), rng.uniform(-.05, .05, (21, 3)), rng.uniform(-.05, .05, (21, 3))
    pose[11], pose[12] = (.15, -.1, 0), (-.15, -.1, 0)
    times = np.arange(frames) * 1000 / fps
    out = np.zeros((frames, 75, 3))
    out[:, :33] = pose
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


class SequenceTest(unittest.TestCase):
    def test_shape(self):
        for mode, dim in FEATURE_DIM.items():
            self.assertEqual(prepare_sequence(**make(), normalization=mode).shape, (30, dim))

    def test_direction_is_kept(self):  # TC-006
        for hands in (("left",), ("left", "right")):
            a = prepare_sequence(**make(direction=1, hands=hands))
            b = prepare_sequence(**make(direction=-1, hands=hands))
            self.assertGreater(np.abs(a - b)[:, LEFT].max(), .1)

    def test_missing_hand_is_zero(self):  # TC-007
        out = prepare_sequence(**make(hands=("right",)))
        self.assertFalse(out[:, LEFT].any())
        self.assertTrue(out[:, RIGHT].any())
        self.assertEqual(out[0, -2:].tolist(), [0, 1])

    def test_short_gap_does_not_mix_zeros(self):
        full, gap = make(), make()
        gap["landmarks"][20:26, LEFT] = 0
        gap["left_detected"][20:26] = False
        a, b = prepare_sequence(**full), prepare_sequence(**gap)
        seen = b[:, -2] == 1
        self.assertTrue(0 < seen.sum() < 30)
        self.assertFalse(b[~seen, LEFT].any())
        np.testing.assert_allclose(a[seen][:, LEFT], b[seen][:, LEFT], atol=1e-5)

    def test_hands_have_fixed_places(self):  # TC-008
        left, right = (prepare_sequence(**make(hands=(h,))) for h in ("left", "right"))
        self.assertTrue(left[:, LEFT].any() and not left[:, RIGHT].any())
        self.assertTrue(right[:, RIGHT].any() and not right[:, LEFT].any())

    def test_saved_sample_matches_live_input(self):  # TC-009
        data = make()
        data["landmarks"] = data["landmarks"].astype(np.float32)
        meta = {k: np.asarray(data[k]).tolist() for k in ("timestamps_ms", "left_detected", "right_detected")}
        meta.update(sign_start_ms=300, sign_end_ms=1500, width=1920, height=1080)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "a.npy")
            np.save(path, data["landmarks"])
            with open(path[:-4] + ".json", "w", encoding="utf-8") as f:
                json.dump(meta, f)
            np.testing.assert_array_equal(load_sample(path), prepare_sequence(**data))

    def test_aspect_ratio_and_frame_rate(self):
        wide = prepare_sequence(**make())
        np.testing.assert_allclose(wide, prepare_sequence(**make(width=640, height=480)), atol=1e-5)
        np.testing.assert_allclose(wide, prepare_sequence(**make(frames=34, fps=17)), atol=1e-5)

    def test_no_pose_is_an_error(self):
        data = make()
        data["landmarks"][:, POSE] = 0
        with self.assertRaises(ValueError):
            prepare_sequence(**data)


if __name__ == "__main__":
    unittest.main()
