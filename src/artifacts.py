"""
학습 결과물의 버전 관리와 호환 확인. 두 환경에서 쓰므로 TensorFlow와 MediaPipe를 import하지 않는다.
"""

import json
import os
import subprocess
from datetime import datetime

MODEL_FILE = 'sign_language_model.h5'
METADATA_FILE = 'metadata.json'

# 전처리의 계산 방법을 바꾸면 번호를 올린다. 번호가 다른 모델로는 추론하지 않는다.
WEBCAM_PREPROCESSING = 'webcam-frame-v1'  # 앞 30프레임, 프레임마다 정규화. 실시간 추론이 쓰는 방식
SEGMENT_PREPROCESSING = {  # 동작 구간을 재샘플링 (src/sequence.py)
    'sequence': 'segment-sequence-v1',
    'frame': 'segment-frame-v1',
}

COMPATIBILITY_KEYS = {
    'preprocessing': '전처리 버전',
    'extraction_mode': '추출 모드',
    'raw_feature_dim': '좌표 차원',
    'sequence_length': '시퀀스 길이',
    'model_complexity': 'MediaPipe model_complexity',
}


def runtime_settings(config, preprocessing):
    """설정 파일이 뜻하는 입력 형식. 학습할 때 기록하고 추론할 때 비교한다."""
    mediapipe = config['mediapipe']
    holistic = mediapipe['use_holistic']
    return {
        'preprocessing': preprocessing,
        'extraction_mode': 'holistic' if holistic else 'hands',
        'raw_feature_dim': 225 if holistic else 63 * mediapipe['max_num_hands'],
        'sequence_length': config['data']['sequence_length'],
        'model_complexity': mediapipe['model_complexity'],
    }


def create_run_dir(root):
    """<root>/<학습 시각>/ 폴더를 새로 만든다. 이미 있으면 번호를 붙인다."""
    name = datetime.now().strftime('%Y%m%d_%H%M%S')
    for suffix in ('', *(f'_{i}' for i in range(2, 100))):
        path = os.path.join(root, name + suffix)
        try:
            os.makedirs(path)
            return path
        except FileExistsError:
            continue
    raise RuntimeError(f"결과 폴더를 만들 수 없습니다: {root}")


def git_state():
    """커밋 해시와 커밋하지 않은 변경 여부. git을 쓸 수 없으면 None"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        commit, status = (subprocess.run(['git', '-C', root, *args], capture_output=True, text=True,
                                         encoding='utf-8', check=True).stdout.strip()
                          for args in (['rev-parse', 'HEAD'], ['status', '--porcelain']))
        return {'commit': commit, 'uncommitted_changes': bool(status)}
    except (OSError, subprocess.CalledProcessError):
        return {'commit': None, 'uncommitted_changes': None}


def write_metadata(folder, config, preprocessing, **details):
    """학습 설정과 결과를 기록한다. 마지막에 저장하므로 이 파일이 있으면 저장이 끝난 것이다."""
    metadata = {
        'schema_version': 1,
        'created_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        **runtime_settings(config, preprocessing), **git_state(), **details,
        'config': {key: config[key] for key in ('data', 'mediapipe', 'model', 'training')},
    }
    with open(os.path.join(folder, METADATA_FILE), 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    return metadata


def read_metadata(folder):
    """메타데이터. 버전 관리를 넣기 전에 만든 모델이면 None"""
    path = os.path.join(folder, METADATA_FILE)
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def differences(metadata, config, preprocessing):
    """모델과 현재 설정이 다른 항목의 설명 목록. 비어 있으면 함께 쓸 수 있다."""
    current = runtime_settings(config, preprocessing)
    return [f"{name}: 모델 {metadata.get(key, '기록 없음')}, 현재 {current[key]}"
            for key, name in COMPATIBILITY_KEYS.items() if metadata.get(key) != current[key]]


def latest_model(root, preprocessing=None):
    """가장 최근에 학습한 모델의 경로. preprocessing을 주면 그 방식의 모델만 찾는다."""
    found = []
    for name in os.listdir(root) if os.path.isdir(root) else []:
        folder = os.path.join(root, name)
        metadata = read_metadata(folder)
        if metadata and 'created_at' in metadata and (
                preprocessing is None or metadata.get('preprocessing') in preprocessing):
            found.append((metadata['created_at'], name, os.path.join(folder, MODEL_FILE)))
    return max(found)[2] if found else None
