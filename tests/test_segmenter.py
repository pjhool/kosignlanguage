"""동작 구간 찾기와 한 번만 확정하는 로직 테스트 (TC-015). 카메라와 모델을 쓰지 않는다."""

import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.dataset import load_features, load_row
from src.segmenter import SignSegmenter, wrist_drop
from src.sequence import prepare_sequence
from tests.helpers import write_sample

PARAMS = yaml.safe_load((Path(__file__).parent.parent / "config.yaml").read_text(encoding="utf-8")
                        )["inference"]["segmentation"]
WIDTH, HEIGHT = 1920, 1080
UP, DOWN = 0.0, 1.4  # 어깨에서 손목까지의 거리 (어깨너비 단위)


def frame(drop):
    """오른 손목만 어깨에서 drop만큼 아래에 있는 자세. 어깨너비는 화면 높이의 0.3배"""
    points = np.zeros((75, 3))
    points[:, :2] = .5, .9
    points[11, :2] = .5 + .15 * HEIGHT / WIDTH, .4
    points[12, :2] = .5 - .15 * HEIGHT / WIDTH, .4
    points[15, 1], points[16, 1] = .4 + .3 * 1.4, .4 + .3 * drop
    return points.reshape(-1)


def feed(target, parts, fps=30, start=0):
    """parts는 (높이, 길이 ms, 손 검출 여부) 목록. 돌려받은 결과만 모은다."""
    out, t = [], start
    for drop, ms, hands in parts:
        for _ in range(round(ms * fps / 1000)):
            result = target(t, frame(drop), hands)
            if result is not None:
                out.append(result)
            t += 1000 / fps
    return out


def segments(parts, params=PARAMS, **options):
    s = SignSegmenter(params)
    return feed(lambda t, x, hands: s.update(t, x, hands, hands, WIDTH, HEIGHT), parts, **options)


REST = (DOWN, 500, True)


def test_wrist_drop_uses_shoulder_width():
    assert wrist_drop(frame(0.5), WIDTH, HEIGHT) == pytest.approx(0.5)
    assert wrist_drop(np.zeros(225), WIDTH, HEIGHT) is None


@pytest.mark.parametrize("fps", [30, 17])
def test_one_segment_per_sign(fps):
    found = segments([REST, (UP, 1000, True), REST, (UP, 1500, True), REST], fps=fps)
    assert len(found) == 2
    assert found[0]["start_ms"] == pytest.approx(500, abs=2000 / fps)
    assert found[0]["end_ms"] == pytest.approx(1500, abs=2000 / fps)
    assert found[1]["end_ms"] - found[1]["start_ms"] == pytest.approx(1500, abs=2000 / fps)
    assert prepare_sequence(**found[0]).shape == (30, 227)


def test_short_loss_does_not_split():
    assert len(segments([REST, (UP, 500, True), (UP, 130, False), (UP, 500, True), REST])) == 1


def test_disappearing_hands_end_the_sign():
    found = segments([REST, (UP, 1000, True), (UP, 1000, False), (UP, 1000, True), REST])
    assert len(found) == 2
    assert found[0]["end_ms"] < 1600


def test_resting_short_and_long_movements_are_ignored():
    assert segments([(DOWN, 3000, True)]) == []
    assert segments([REST, (UP, 150, True), REST]) == []
    found = segments([REST, (UP, PARAMS["max_ms"] + 2000, True), REST, (UP, 1000, True), REST])
    assert len(found) == 1 and found[0]["start_ms"] > PARAMS["max_ms"]


def test_reset_discards_the_sign_in_progress():
    s = SignSegmenter(PARAMS)
    update = lambda t, x, hands: s.update(t, x, hands, hands, WIDTH, HEIGHT)
    feed(update, [REST, (UP, 1000, True)])
    s.reset()
    assert feed(update, [REST], start=2000) == []


def test_bad_params_and_order():
    bad = copy.deepcopy(PARAMS)
    bad["start_height"] = bad["end_height"] + .1
    with pytest.raises(ValueError):
        SignSegmenter(bad)
    s = SignSegmenter(PARAMS)
    s.update(10, frame(DOWN), True, True, WIDTH, HEIGHT)
    with pytest.raises(ValueError):
        s.update(10, frame(DOWN), True, True, WIDTH, HEIGHT)


def test_training_uses_the_same_segment_as_inference(tmp_path):
    path = write_sample(tmp_path, raised_ms=(400, 1400))  # 형태소 구간은 300 ~ 1500ms
    row = dict(path=str(path), segment="sign")
    assert (load_row(row)["start_ms"], load_row(row)["end_ms"]) == (300, 1500)
    sample = load_row(row, PARAMS)
    assert sample["start_ms"] == pytest.approx(400) and sample["end_ms"] == pytest.approx(1400)
    assert load_row(dict(row, segment="before"), PARAMS)["end_ms"] == sample["start_ms"]

    # 학습 입력이 실시간으로 프레임을 넣어 얻은 입력과 같다
    s, live = SignSegmenter(PARAMS), []
    for t, x, left, right in zip(*(sample[k] for k in (
            "timestamps_ms", "landmarks", "left_detected", "right_detected"))):
        live.append(s.update(t, x, left, right, sample["width"], sample["height"]))
    live = [x for x in live if x]
    assert len(live) == 1
    np.testing.assert_allclose(load_features([row], segmentation=PARAMS)[0],
                               prepare_sequence(**live[0]), atol=1e-5)


def test_sample_without_a_single_segment_is_reported(tmp_path):
    path = write_sample(tmp_path, raised_ms=(5000, 6000))
    with pytest.raises(ValueError, match="WORD1508"):
        load_row(dict(path=str(path), segment="sign"), PARAMS)


def test_recognizer_confirms_once_and_rejects():  # TC-015, TC-017
    pytest.importorskip("mediapipe")
    from src.inference import NO_SIGN, SignRecognizer
    answers = iter([[.9, .1], [.1, .9], [.6, .4]])
    calls = []

    def predict(x):
        calls.append(x.shape)
        return [next(answers)]
    r = SignRecognizer(predict, ["힘", NO_SIGN], PARAMS, 0.7)
    sign = (UP, 1000, True)
    results = feed(lambda t, x, hands: r.update(t, x, (hands, hands), WIDTH, HEIGHT),
                   [REST, sign, REST, sign, REST, sign, REST])
    assert [(label, accepted) for label, _, accepted in results] == [
        ("힘", True), (NO_SIGN, False), ("힘", False)]
    assert calls == [(1, 30, 227)] * 3  # 한 동작에 예측도 한 번만 한다
