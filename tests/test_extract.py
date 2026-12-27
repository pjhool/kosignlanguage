"""손 검출 판정과 AI Hub 추출 스크립트 테스트 (TC-002, TC-004). 추론 환경(.venv)에서 실행한다."""

import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from utils.mediapipe_utils import MediaPipeHandler
except ImportError:
    raise unittest.SkipTest("MediaPipe가 없는 학습 환경")

from tools.extract_aihub import build_metadata, is_done, load_morphemes, parse_words, unpack

CONFIG = {"model_complexity": 1, "min_detection_confidence": .5, "min_tracking_confidence": .5}


def detect(holistic, **results):
    handler = SimpleNamespace(use_holistic=holistic)
    return MediaPipeHandler.detect_hands(handler, SimpleNamespace(**results))


def morpheme(name, *spans):
    return json.dumps({"data": [{"start": a, "end": b, "attributes": [{"name": name}]} for a, b in spans]})


class ExtractTest(unittest.TestCase):
    def test_detection(self):  # TC-002
        body = dict(pose_landmarks=object(), left_hand_landmarks=None)
        self.assertEqual(detect(True, right_hand_landmarks=None, **body), (False, False))
        self.assertEqual(detect(True, right_hand_landmarks=object(), **body), (False, True))
        self.assertEqual(detect(False, multi_handedness=None), (False, False))

    def test_metadata(self):  # TC-004
        entry = {"label": "힘", "start_ms": 500, "end_ms": 900}
        args = ((1920, 1080), 30.0, [True] * 30, [False] * 30, CONFIG, "0")
        meta = build_metadata("NIA_SL_WORD1508_REAL01_F", entry, *args)
        for key in ("timestamps_ms", "left_detected", "right_detected"):
            self.assertEqual(len(meta[key]), meta["num_frames"])
        self.assertEqual((meta["label"], meta["signer_id"], meta["view"], meta["width"]), ("힘", "REAL01", "F", 1920))
        with self.assertRaises(ValueError):
            build_metadata("NIA_SL_WORD1508_REAL01_F", dict(entry, end_ms=1200), *args)

    def test_morphemes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "m.zip")
            with zipfile.ZipFile(path, "w") as z:
                for n, name in ((1, "힘"), (2, "힘"), (3, "흠")):
                    z.writestr(f"morpheme/0{n}/NIA_SL_WORD1508_REAL0{n}_F_morpheme.json", morpheme(name, (1, 2), (3, 4)))
                z.writestr("morpheme/01/NIA_SL_WORD1511_REAL01_F_morpheme.json", '{"data": []}')
            got = load_morphemes([path], parse_words("1508,1511-1512"))
        self.assertEqual(got["NIA_SL_WORD1508_REAL01_F"], {"label": "힘", "start_ms": 1000, "end_ms": 4000})
        self.assertIn("다름", got["NIA_SL_WORD1508_REAL03_F"])
        self.assertIn("오류", got["NIA_SL_WORD1511_REAL01_F"])

    def test_unpack_selects_only_requested(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "v.zip")
            with zipfile.ZipFile(path, "w") as z:
                for word, view in ((1508, "F"), (1508, "U"), (1600, "F")):
                    z.writestr(f"01/NIA_SL_WORD{word}_REAL01_{view}.mp4", b"x")
            files = unpack(path, Path(folder) / "out", {1508}, "FLR")
            self.assertEqual([f.name for f in files], ["NIA_SL_WORD1508_REAL01_F.mp4"])
            self.assertEqual(files[0].read_bytes(), b"x")

    def test_incomplete_result_is_not_done(self):
        with tempfile.TemporaryDirectory() as folder:
            npy = Path(folder) / "a.npy"
            np.save(npy, np.zeros((5, 225), np.float32))
            self.assertFalse(is_done(npy))
            npy.with_suffix(".json").write_text('{"num_frames": 6, "feature_dim": 225}')
            self.assertFalse(is_done(npy))
            npy.with_suffix(".json").write_text('{"num_frames": 5, "feature_dim": 225}')
            self.assertTrue(is_done(npy))


if __name__ == "__main__":
    unittest.main()
