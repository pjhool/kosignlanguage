"""
동작 구간 재샘플링과 시퀀스 정규화

학습과 추론이 함께 쓰는 전처리다. 학습 환경에는 MediaPipe가 없으므로 NumPy만 쓴다.
"""

import json
import os

import numpy as np

from src.preprocessing import LandmarkPreprocessor

RAW_DIM = 225  # 포즈 33점 + 왼손 21점 + 오른손 21점, 점마다 x, y, z
POSE, LEFT, RIGHT = slice(0, 99), slice(99, 162), slice(162, 225)
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12  # 포즈에서의 점 번호

# 'sequence': 시퀀스 전체에 같은 원점과 크기를 적용하고 손 검출 여부 2개를 덧붙인다
# 'frame': 비교용. 기존 방식대로 프레임마다 0번 점을 원점으로 삼는다
FEATURE_DIM = {'sequence': RAW_DIM + 2, 'frame': RAW_DIM}


def _resample(values, detected, times, targets):
    """검출된 프레임만으로 보간한다. 가장 가까운 프레임이 미검출이면 0으로 남긴다."""
    out = np.zeros((len(targets), values.shape[1]))
    nearest = np.abs(times[None, :] - targets[:, None]).argmin(axis=1)
    present = detected[nearest]
    if present.any():
        for column in range(values.shape[1]):
            out[present, column] = np.interp(
                targets[present], times[detected], values[detected, column])
    return out, present


def prepare_sequence(landmarks, timestamps_ms, left_detected, right_detected,
                     start_ms, end_ms, width, height,
                     length=30, normalization='sequence'):
    """
    Holistic 좌표에서 동작 구간을 잘라 모델 입력으로 만든다.
    
    Args:
        landmarks: (프레임 수, 225) 정규화하지 않은 좌표. 미검출은 0
        timestamps_ms: 프레임마다의 시각
        left_detected, right_detected: 프레임마다의 손 검출 여부
        start_ms, end_ms: 동작 구간
        width, height: 화면 크기. 좌표가 가로와 세로로 각각 나눈 값이라 비율 보정에 쓴다
        length: 결과 프레임 수
        normalization: 'sequence' 또는 'frame'
    
    Returns:
        (length, FEATURE_DIM[normalization]) float32 배열
    """
    if normalization not in FEATURE_DIM:
        raise ValueError(f"지원하지 않는 정규화: {normalization}")
    x = np.asarray(landmarks, dtype=np.float64)
    times = np.asarray(timestamps_ms, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != RAW_DIM:
        raise ValueError(f"Holistic 좌표(225차원)가 아닙니다: {x.shape}")
    if not len(x) == len(times) == len(left_detected) == len(right_detected):
        raise ValueError("좌표, 시각, 검출 여부의 길이가 다릅니다")
    if not start_ms < end_ms:
        raise ValueError(f"동작 구간이 잘못됐습니다: {start_ms} ~ {end_ms}")
    
    targets = np.linspace(start_ms, end_ms, length)
    masks = {'pose': x[:, POSE].any(axis=1),
             'left': np.asarray(left_detected, dtype=bool),
             'right': np.asarray(right_detected, dtype=bool)}
    parts, present = [], {}
    for name, columns in (('pose', POSE), ('left', LEFT), ('right', RIGHT)):
        values, present[name] = _resample(x[:, columns], masks[name], times, targets)
        parts.append(values)
    resampled = np.concatenate(parts, axis=1)
    
    if normalization == 'frame':
        normalize = LandmarkPreprocessor().normalize_landmarks
        return np.stack([normalize(frame) for frame in resampled]).astype(np.float32)
    
    points = resampled.reshape(length, -1, 3)
    # MediaPipe의 z는 x와 같은 단위다. 모두 화면 높이를 1로 하는 단위로 맞춘다
    points[:, :, [0, 2]] *= width / height
    
    if not present['pose'].any():
        raise ValueError("동작 구간에서 몸이 검출되지 않아 정규화할 수 없습니다")
    shoulders = points[present['pose']][:, [LEFT_SHOULDER, RIGHT_SHOULDER]]
    origin = np.median(shoulders.mean(axis=1), axis=0)
    scale = np.median(np.linalg.norm(shoulders[:, 0, :2] - shoulders[:, 1, :2], axis=1))
    if scale <= 0:
        raise ValueError("어깨너비가 0이라 정규화할 수 없습니다")
    points = (points - origin) / scale
    
    # 원점을 옮기면 빈자리의 0이 다른 값이 되므로 다시 0으로 채운다
    out = points.reshape(length, -1)
    out[~present['pose'], POSE] = 0
    out[~present['left'], LEFT] = 0
    out[~present['right'], RIGHT] = 0
    flags = np.stack([present['left'], present['right']], axis=1)
    return np.concatenate([out, flags], axis=1).astype(np.float32)


def load_raw(npy_path, segment='sign'):
    """
    저장된 좌표와 메타데이터(.json)를 prepare_sequence의 인자로 읽는다.
    
    Args:
        segment: 'sign'은 동작 구간, 'before'는 동작이 시작되기 전의 준비 장면
    """
    with open(os.path.splitext(npy_path)[0] + '.json', encoding='utf-8') as f:
        meta = json.load(f)
    if segment == 'sign':
        start, end = meta['sign_start_ms'], meta['sign_end_ms']
    elif segment == 'before':
        start, end = 0, meta['sign_start_ms']
    else:
        raise ValueError(f"지원하지 않는 구간: {segment}")
    return {'landmarks': np.load(npy_path), 'start_ms': start, 'end_ms': end,
            **{key: meta[key] for key in ('timestamps_ms', 'left_detected', 'right_detected',
                                          'width', 'height')}}


def load_sample(npy_path, segment='sign', length=30, normalization='sequence'):
    """저장된 샘플 하나를 모델 입력으로 만든다. segment는 load_raw와 같다."""
    return prepare_sequence(**load_raw(npy_path, segment), length=length, normalization=normalization)
