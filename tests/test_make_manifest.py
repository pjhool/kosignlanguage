"""샘플 목록에 "동작 없음" 단어를 더하는 규칙 테스트. 합성 데이터만 쓴다."""

from pathlib import Path

import yaml

from tests.helpers import write_sample
from tools.make_sample_manifest import NONE_LABEL, build_extra

PARAMS = yaml.safe_load((Path(__file__).parent.parent / "config.yaml").read_text(encoding="utf-8")
                        )["inference"]["segmentation"]


def test_extra_words_are_split_and_filtered(tmp_path):
    good = dict(raised_ms=(400, 1400))
    write_sample(tmp_path, label="가", word=1600, **good)
    write_sample(tmp_path, label="나", word=1601, **good)
    write_sample(tmp_path, label="기존", word=1501, **good)            # 고정된 목록에 이미 있다
    write_sample(tmp_path, label="좌측", word=1602, view="L", **good)
    write_sample(tmp_path, label="다른 사람", word=1604, signer="REAL02", **good)
    write_sample(tmp_path, label="노래방", word=1606, **good)          # MVP 단어와 이름이 겹친다
    write_sample(tmp_path, label="다", word=1608, raised_ms=(5000, 6000))  # 동작을 찾을 수 없다
    rows, skipped = build_extra(tmp_path, "REAL01", PARAMS)
    assert [(Path(r["path"]).parent.name, r["use"]) for r in rows] == [("가", "train"), ("나", "check")]
    assert {r["label"] for r in rows} == {NONE_LABEL}
    assert len(skipped) == 2
