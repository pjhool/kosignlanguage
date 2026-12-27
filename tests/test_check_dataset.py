"""데이터셋 점검 명령 테스트 (TC-005)"""

import hashlib

import numpy as np

from tests.helpers import write_sample
from tools.check_dataset import check


def snapshot(root):
    return {p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).digest())
            for p in root.rglob("*") if p.is_file()}


def test_finds_every_bad_sample_without_changes(tmp_path):
    write_sample(tmp_path, word=1)
    expected = {}

    def bad(word, reason, **options):
        npy = write_sample(tmp_path, word=word, signer=f"REAL{word:02d}", **options)
        expected[npy.relative_to(tmp_path).as_posix()] = reason
        return npy

    np.save(bad(2, "차원이 다름"), np.zeros((60, 126), np.float32))
    np.save(bad(3, "빈 샘플"), np.zeros((0, 225), np.float32))
    bad(4, "손 검출률", hands=())
    bad(5, "동작 구간이 비정상", change={"sign_end_ms": 9000})
    bad(6, "동작 구간이 비정상", change={"sign_start_ms": 1500, "sign_end_ms": 300})
    bad(7, "프레임 수가 맞지 않음", change={"left_detected": [True]})
    bad(8, "메타데이터를 읽을 수 없음").with_suffix(".json").unlink()
    bad(9, "메타데이터 항목 없음", change={"fps": None})
    bad(10, "라벨이 폴더 이름과 다름", change={"label": "낚시"})
    bad(11, "좌표를 읽을 수 없음").write_bytes(b"broken")
    np.save(bad(12, "숫자가 아닌 값"), np.full((60, 225), np.nan, np.float32))
    orphan = bad(13, "")
    del expected[orphan.relative_to(tmp_path).as_posix()]
    expected[orphan.with_suffix(".json").relative_to(tmp_path).as_posix()] = "좌표 파일(.npy)이 없음"
    orphan.unlink()

    before = snapshot(tmp_path)
    _, found, _ = check(tmp_path)
    assert set(found) == set(expected)
    for name, reason in expected.items():
        assert reason in "; ".join(found[name]), name
    assert snapshot(tmp_path) == before


def test_reports_missing_signer_and_duplicates(tmp_path):
    for word, label in ((1, "힘"), (2, "낚시")):
        write_sample(tmp_path, label=label, word=word, direction=word)
    write_sample(tmp_path, label="힘", word=1, signer="REAL02", frames=61)
    write_sample(tmp_path, label="힘", word=3, direction=1)
    samples, bad, notes = check(tmp_path, signers=3)
    text = "\n".join(notes)
    assert len(samples) == 4 and not bad
    assert "수어자가 빠진 단어: 낚시 - REAL02" in text
    assert "수어자가 부족한 단어: 힘 - 2/3명" in text
    assert "단어, 수어자, 각도가 같은 샘플" in text
    assert "내용이 같은 파일" in text
