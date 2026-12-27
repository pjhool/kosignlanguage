"""
목록 파일(.csv)로 학습 데이터를 만든다. 학습 환경에서도 쓰므로 NumPy만 쓴다.
"""

import csv
import hashlib
import os

import numpy as np

from src.augment import augment_sample
from src.segmenter import find_segments
from src.sequence import load_raw, prepare_sequence


def read_manifest(path):
    """목록 파일의 행. path, label, signer_id, view, segment, use 열이 있어야 한다."""
    with open(path, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"목록 파일이 비어 있습니다: {path}")
    return rows


def dataset_version(rows):
    """목록, 좌표, 메타데이터 중 하나라도 바뀌면 달라지는 값"""
    digest = hashlib.sha256()
    for row in rows:
        digest.update(repr(sorted(row.items())).encode('utf-8'))
        for path in (row['path'], os.path.splitext(row['path'])[0] + '.json'):
            with open(path, 'rb') as f:
                digest.update(hashlib.sha256(f.read()).digest())
    return digest.hexdigest()[:12]


def load_row(row, segmentation=None):
    """
    목록 파일의 한 행을 prepare_sequence의 인자로 읽는다.
    
    Args:
        segmentation: config.yaml의 inference.segmentation. 주면 형태소 구간 대신
            실시간 추론과 같은 방법으로 찾은 구간을 쓴다
    """
    sample = load_raw(row['path'], row['segment'])
    if segmentation is not None:
        found = find_segments(sample, segmentation)
        if len(found) != 1:
            raise ValueError(f"동작 구간을 하나만 찾아야 하는데 {len(found)}개입니다: {row['path']}")
        start, end = found[0]
        # 준비 장면('before')은 찾은 동작이 시작되기 전까지다
        sample.update({'end_ms': start} if row['segment'] == 'before' else {'start_ms': start, 'end_ms': end})
    return sample


def load_features(rows, length=30, normalization='sequence', segmentation=None):
    """증강하지 않은 모델 입력. 확인과 평가에는 항상 이 값을 쓴다. segmentation은 load_row와 같다."""
    return np.stack([prepare_sequence(**load_row(r, segmentation),
                                      length=length, normalization=normalization) for r in rows])


def augmented_features(rows, params, length=30, seed=42, segmentation=None):
    """
    학습용 샘플마다 params['copies']개의 증강 샘플을 만든다. segmentation은 load_row와 같다.
    
    Returns:
        (증강 샘플, 각 샘플이 rows의 몇 번째에서 왔는지)
    """
    not_train = sorted({r['use'] for r in rows} - {'train'})
    if not_train:
        raise ValueError(f"학습용이 아닌 샘플은 증강하지 않습니다: {not_train}")
    raws = [load_row(r, segmentation) for r in rows]
    out, source = [], []
    for i, (row, raw) in enumerate(zip(rows, raws)):
        for copy in range(params['copies']):
            rng = np.random.default_rng([seed, i, copy])
            out.append(augment_sample(raw, params, rng, length, row['segment']))
            source.append(i)
    return np.stack(out), np.array(source)
