"""테스트 공통 설정"""

from importlib.util import find_spec

# Windows에서는 scikit-learn이나 TensorFlow를 먼저 불러오면 MediaPipe의 DLL을 읽지 못한다.
# 추론 환경에서는 가장 먼저 불러오고, 학습 환경에는 MediaPipe가 없으므로 넘어간다.
if find_spec("mediapipe"):
    import mediapipe  # noqa: F401
