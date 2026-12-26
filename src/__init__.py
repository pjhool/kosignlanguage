# Source 패키지 초기화 파일

_EXPORTS = {
    'DataCollector': '.data_collection',
    'LandmarkPreprocessor': '.preprocessing',
    'create_sequences': '.preprocessing',
    'augment_landmarks': '.preprocessing',
    'create_model': '.model',
    'compile_model': '.model',
    'SignLanguageTrainer': '.train',
    'SignLanguageInference': '.inference',
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    """하위 모듈을 처음 쓸 때 import (GPU 학습 환경에는 MediaPipe와 TTS가 없다)"""
    if name in _EXPORTS:
        from importlib import import_module
        return getattr(import_module(_EXPORTS[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
