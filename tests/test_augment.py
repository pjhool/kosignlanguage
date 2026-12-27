"""시퀀스 단위 증강 테스트"""

import numpy as np
import pytest

from src.augment import augment_sample
from src.dataset import augmented_features, load_features
from src.sequence import LEFT, RAW_DIM, RIGHT, prepare_sequence
from tests.helpers import make, write_sample

OFF = dict(copies=2, rotation_deg=0, scale=0, time_warp=0, boundary_ms=0, hand_dropout_prob=0, hand_dropout_ms=0)
ON = dict(copies=2, rotation_deg=10, scale=.1, time_warp=.3, boundary_ms=100, hand_dropout_prob=1, hand_dropout_ms=300)


def run(params, seed=0, segment="sign", **options):
    return augment_sample(make(**options), params, np.random.default_rng(seed), segment=segment)


def test_all_off_is_identity():
    np.testing.assert_allclose(run(OFF), prepare_sequence(**make()), atol=1e-6)


def test_same_seed_same_result_and_input_is_kept():
    data = make()
    before = data["landmarks"].copy()
    a, b = (augment_sample(data, ON, np.random.default_rng(1)) for _ in range(2))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(data["landmarks"], before)
    assert data["left_detected"].all()
    assert np.abs(a - run(ON, seed=2)).max() > .01


def test_one_rotation_and_scale_for_every_frame():
    """모든 프레임에서 같은 회전과 크기를 되돌리면 원본이 나온다."""
    base = prepare_sequence(**make())[:, :RAW_DIM].reshape(30, -1, 3)
    out = run(dict(OFF, rotation_deg=10, scale=.1))[:, :RAW_DIM].reshape(30, -1, 3)
    a, b = base[0, :, :2], out[0, :, :2]
    transform = np.linalg.lstsq(a, b, rcond=None)[0]
    assert np.abs(transform - np.eye(2)).max() > .01
    np.testing.assert_allclose(base[:, :, :2] @ transform, out[:, :, :2], atol=1e-4)


def test_missing_hands_stay_zero():
    for seed in range(20):
        out = run(ON, seed, hands=("right",))
        assert not out[:, LEFT].any() and not out[:, -2].any()
    dropped = 0
    for seed in range(20):
        out = run(ON, seed)
        for flag, columns in ((-2, LEFT), (-1, RIGHT)):
            missing = out[:, flag] == 0
            dropped += missing.sum()
            assert not out[missing, columns].any()
            assert out[~missing, columns].any(axis=1).all()
    assert dropped > 0


def test_before_segment_never_reaches_the_sign():
    """동작이 시작되는 1500ms부터 손이 보이는 영상. 준비 장면에는 손이 없어야 한다."""
    data = make()
    late = data["timestamps_ms"] >= 1500
    data["left_detected"] = data["right_detected"] = late
    data["landmarks"][~late, 99:] = 0
    data.update(start_ms=0, end_ms=1400)
    for seed in range(20):
        out = augment_sample(data, dict(ON, hand_dropout_prob=0), np.random.default_rng(seed), segment="before")
        assert not out[:, LEFT].any()


def test_check_samples_are_never_augmented(tmp_path):
    path = str(write_sample(tmp_path))
    train = dict(path=path, segment="sign", use="train")
    out, source = augmented_features([train, train], ON)
    assert out.shape == (4, 30, RAW_DIM + 2) and source.tolist() == [0, 0, 1, 1]
    np.testing.assert_array_equal(out, augmented_features([train, train], ON)[0])
    with pytest.raises(ValueError):
        augmented_features([train, dict(train, use="check")], ON)
    np.testing.assert_array_equal(load_features([dict(train, use="check")])[0],
                                  prepare_sequence(**dict(make(), landmarks=np.load(path))))
