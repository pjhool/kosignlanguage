# Utils 패키지 초기화 파일

_EXPORTS = {
    'MediaPipeHandler': '.mediapipe_utils',
    'TTSHandler': '.tts_utils',
    'draw_text': '.visualization',
    'draw_info_panel': '.visualization',
    'plot_landmarks': '.visualization',
    'visualize_training_history': '.visualization',
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    """하위 모듈을 처음 쓸 때 import (GPU 학습 환경에는 MediaPipe와 TTS가 없다)"""
    if name in _EXPORTS:
        from importlib import import_module
        return getattr(import_module(_EXPORTS[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
