"""구간 재샘플링과 정규화 테스트 (TC-006 ~ TC-009). 합성 데이터만 쓰며 두 환경에서 실행한다.

    python -m pytest
"""

import json
import os
import tempfile
import unittest

import numpy as np

from src.sequence import FEATURE_DIM, LEFT, POSE, RIGHT, load_sample, prepare_sequence
from tests.helpers import make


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
