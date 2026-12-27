"""
시퀀스 단위 데이터 증강

한 시퀀스의 모든 프레임에 같은 값을 적용한다. 학습 데이터에만 쓴다.
좌우 반전은 수화의 뜻이 바뀔 수 있어 쓰지 않는다. 학습 환경에서도 쓰므로 NumPy만 쓴다.
"""

import numpy as np

from src.sequence import LEFT, POSE, RAW_DIM, RIGHT, prepare_sequence

HANDS = (('left_detected', LEFT), ('right_detected', RIGHT))


def _warp_time(times, start, end, amount):
    """구간의 양 끝은 그대로 두고 앞뒤의 속도를 바꾼다. |amount| < 1이면 순서가 유지된다."""
    u = (times - start) / (end - start)
    inside = (u > 0) & (u < 1)
    warped = times.copy()
    warped[inside] = start + (end - start) * (u + amount * np.sin(np.pi * u) / np.pi)[inside]
    return warped


def augment_sample(sample, params, rng, length=30, segment='sign'):
    """
    원본 좌표를 바꾼 뒤 'sequence' 정규화까지 마친 모델 입력을 만든다. 원본은 바뀌지 않는다.
    
    Args:
        sample: src.sequence.load_raw의 결과
        params: config.yaml의 training.augmentation
        rng: numpy.random.Generator. 같은 시드면 결과가 같다
        segment: 'before'(준비 장면)이면 구간의 끝을 뒤로 늘리지 않아 동작이 섞이지 않는다
    """
    data = dict(sample)
    x = np.array(data['landmarks'], dtype=np.float64)
    times = np.array(data['timestamps_ms'], dtype=np.float64)
    
    # 구간의 경계: 실시간에서는 동작의 시작과 끝을 정확히 찾지 못한다
    jitter = min(params['boundary_ms'], (data['end_ms'] - data['start_ms']) / 4)
    start = max(0.0, data['start_ms'] + rng.uniform(-jitter, jitter))
    end = data['end_ms'] + rng.uniform(-jitter, 0 if segment == 'before' else jitter)
    end = min(end, max(times[-1], data['end_ms']))
    
    # 속도: 구간 전체의 빠르기는 재샘플링에서 사라지므로 구간 안의 빠르기를 바꾼다
    times = _warp_time(times, start, end, rng.uniform(-params['time_warp'], params['time_warp']))
    
    # 짧은 손 미검출
    for key, columns in HANDS:
        detected = np.array(data[key], dtype=bool)
        drop, at = rng.random() < params['hand_dropout_prob'], rng.uniform(start, end)
        width = rng.uniform(0, params['hand_dropout_ms'])
        if drop:
            gap = (times >= at) & (times < at + width)
            detected[gap] = False
            x[gap, columns] = 0
        data[key] = detected
    
    data.update(landmarks=x, timestamps_ms=times, start_ms=start, end_ms=end)
    out = prepare_sequence(**data, length=length)
    
    # 회전과 크기: 정규화한 뒤라 어깨 중점이 원점이고 화면 비율이 보정되어 있다
    angle = np.radians(rng.uniform(-params['rotation_deg'], params['rotation_deg']))
    size = 1 + rng.uniform(-params['scale'], params['scale'])
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    points = out[:, :RAW_DIM].reshape(length, -1, 3)
    # 빈자리의 0은 회전하고 키워도 0이다
    out[:, :RAW_DIM] = (points @ rotation.T * size).reshape(length, -1)
    return out
