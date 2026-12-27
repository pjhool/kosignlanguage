"""
실시간 좌표에서 동작의 시작과 끝을 찾는다

손목을 기준 높이 위로 들면 시작, 내리거나 손이 사라진 채 일정 시간이 지나면 끝으로 본다.
한 동작에 구간을 한 번만 내보내므로 결과도 한 번만 확정된다. 카메라와 모델 없이 시험할 수
있도록 NumPy만 쓴다.
"""

from collections import deque

import numpy as np

from src.sequence import LEFT_SHOULDER, RAW_DIM, RIGHT_SHOULDER

LEFT_WRIST, RIGHT_WRIST = 15, 16  # 포즈에서의 점 번호


def wrist_drop(landmarks, width, height):
    """
    더 높이 든 손목이 어깨보다 얼마나 아래에 있는지. 단위는 어깨너비이고 작을수록 높이 든 것이다.
    몸이 검출되지 않으면 None
    """
    points = np.asarray(landmarks, dtype=np.float64)[:99].reshape(33, 3)
    if not points.any():
        return None
    points = points[:, :2] * [width / height, 1]
    left, right = points[LEFT_SHOULDER], points[RIGHT_SHOULDER]
    scale = np.linalg.norm(left - right)
    if scale <= 0:
        return None
    return (min(points[LEFT_WRIST, 1], points[RIGHT_WRIST, 1]) - (left[1] + right[1]) / 2) / scale


class SignSegmenter:
    """프레임을 하나씩 받아 동작이 끝나면 그 구간을 돌려준다."""
    
    IDLE, MOVING, BLOCKED = 'idle', 'moving', 'blocked'
    
    def __init__(self, params):
        """
        Args:
            params: config.yaml의 inference.segmentation
        """
        self.start_height = params['start_height']
        self.end_height = params['end_height']
        self.end_ms = params['end_ms']
        self.min_ms = params['min_ms']
        self.max_ms = params['max_ms']
        if self.start_height > self.end_height:
            raise ValueError("start_height는 end_height보다 클 수 없습니다")
        if not 0 < self.min_ms < self.max_ms:
            raise ValueError("min_ms는 0보다 크고 max_ms보다 작아야 합니다")
        self.reset()
    
    def reset(self):
        """버퍼와 상태를 처음으로 되돌린다."""
        self.state = self.IDLE
        self.frames = deque()
        self.start = self.last_raised = None
    
    def update(self, timestamp_ms, landmarks, left_detected, right_detected, width, height):
        """
        프레임 하나를 넣는다.
        
        Args:
            timestamp_ms: 프레임의 시각. 앞 프레임보다 커야 한다
            landmarks: Holistic 원본 좌표 (225,)
        
        Returns:
            동작이 끝났으면 src.sequence.prepare_sequence의 인자, 아니면 None
        """
        landmarks = np.asarray(landmarks)
        if landmarks.shape != (RAW_DIM,):
            raise ValueError(f"Holistic 좌표(225차원)가 아닙니다: {landmarks.shape}")
        if self.frames and timestamp_ms <= self.frames[-1][0]:
            raise ValueError("프레임의 시각이 앞 프레임보다 커야 합니다")
        self.frames.append((timestamp_ms, landmarks, left_detected, right_detected))
        
        drop = wrist_drop(landmarks, width, height)
        limit = self.start_height if self.state == self.IDLE else self.end_height
        # 손이 검출되지 않으면 손목 추정값을 믿지 않는다
        raised = drop is not None and drop < limit and (left_detected or right_detected)
        if raised:
            self.last_raised = timestamp_ms
        
        if self.state == self.IDLE:
            if raised:
                self.state, self.start = self.MOVING, timestamp_ms
            else:
                # 보간에 쓸 직전 프레임만 남긴다
                while len(self.frames) > 2:
                    self.frames.popleft()
            return None
        
        if timestamp_ms - self.last_raised >= self.end_ms:
            segment = self._segment(width, height) if self.state == self.MOVING else None
            last = self.frames[-1]
            self.reset()
            self.frames.append(last)
            return segment
        
        if self.state == self.MOVING and timestamp_ms - self.start > self.max_ms:
            # 손을 계속 들고 있는 경우. 손을 내릴 때까지 기다린다
            self.state = self.BLOCKED
        if self.state == self.BLOCKED:
            self.frames = deque([self.frames[-1]])
        return None
    
    def _segment(self, width, height):
        if self.last_raised - self.start < self.min_ms:
            return None
        times, landmarks, left, right = zip(*self.frames)
        return dict(landmarks=np.stack(landmarks), timestamps_ms=np.array(times),
                    left_detected=np.array(left), right_detected=np.array(right),
                    start_ms=self.start, end_ms=self.last_raised, width=width, height=height)


def find_segments(sample, params, step=1):
    """
    저장된 전체 길이 좌표를 실시간처럼 프레임 순서대로 넣어 찾은 (시작, 끝) 목록
    
    Args:
        sample: src.sequence.load_raw의 결과
        params: config.yaml의 inference.segmentation
        step: 2면 한 프레임씩 건너뛰어 절반의 FPS를 흉내 낸다
    """
    segmenter, found = SignSegmenter(params), []
    for i in range(0, len(sample['landmarks']), step):
        segment = segmenter.update(sample['timestamps_ms'][i], sample['landmarks'][i],
                                   sample['left_detected'][i], sample['right_detected'][i],
                                   sample['width'], sample['height'])
        if segment:
            found.append((segment['start_ms'], segment['end_ms']))
    return found
