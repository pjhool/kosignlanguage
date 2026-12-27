"""학습 결과물의 버전 관리와 호환 확인 테스트 (TC-011, TC-014). 합성 데이터로 짧게 학습한다."""

import copy
import csv
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.artifacts import (SEGMENT_PREPROCESSING, WEBCAM_PREPROCESSING, create_run_dir, differences,
                           latest_model, read_metadata, write_metadata)
from src.dataset import dataset_version, read_manifest
from tests.helpers import write_sample

CONFIG = yaml.safe_load((Path(__file__).parent.parent / "config.yaml").read_text(encoding="utf-8"))


@pytest.fixture
def config(tmp_path):
    c = copy.deepcopy(CONFIG)
    c["training"].update(epochs=1, model_save_path=str(tmp_path / "models"),
                         checkpoint_path=str(tmp_path / "checkpoints"))
    c["training"]["augmentation"].update(enabled=True, copies=2)
    c["model"].update(hidden_dim=4)
    return c


def test_differences_name_the_changed_items(config, tmp_path):  # TC-014
    write_metadata(tmp_path, config, WEBCAM_PREPROCESSING)
    meta = read_metadata(tmp_path)
    assert differences(meta, config, WEBCAM_PREPROCESSING) == []
    config["mediapipe"]["use_holistic"] = not config["mediapipe"]["use_holistic"]
    config["data"]["sequence_length"] += 1
    text = "\n".join(differences(meta, config, SEGMENT_PREPROCESSING["sequence"]))
    for name in ("전처리 버전", "추출 모드", "좌표 차원", "시퀀스 길이"):
        assert name in text


def test_run_dirs_do_not_collide(tmp_path):
    assert len({create_run_dir(tmp_path) for _ in range(3)}) == 3


def test_manifest_training_keeps_previous_model(config, tmp_path):
    from src.train import SignLanguageTrainer
    rows = []
    for word, label in enumerate(("가", "나"), 1):
        for view in "FLU":
            npy = write_sample(tmp_path / "raw", label=label, word=word, view=view, direction=word * 2 - 3,
                               raised_ms=(400, 1400))
            rows.append(dict(path=str(npy), label=label, signer_id="REAL01", view=view, segment="sign",
                             use="check" if view == "U" else "train"))
    manifest = tmp_path / "m.csv"
    with open(manifest, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)

    first, results = SignLanguageTrainer(config).run_manifest(str(manifest))
    before = Path(first, "sign_language_model.h5").read_bytes()
    second, _ = SignLanguageTrainer(config).run_manifest(str(manifest), boundaries="label")
    assert first != second and Path(first, "sign_language_model.h5").read_bytes() == before
    assert results["train"]["total"] == 4 and results["check"]["total"] == 2

    meta = read_metadata(first)
    for key in ("extraction_mode", "raw_feature_dim", "input_dim", "sequence_length", "preprocessing",
                "dataset_version", "config", "commit", "seed", "results"):
        assert key in meta
    assert meta["config"]["training"]["augmentation"]["copies"] == 2
    assert meta["boundaries"] == "detected" and meta["segmentation"] == config["inference"]["segmentation"]
    assert read_metadata(second)["segmentation"] is None
    assert differences(meta, config, WEBCAM_PREPROCESSING)  # 웹캠 방식으로는 쓸 수 없다
    root = config["training"]["model_save_path"]
    assert Path(latest_model(root)).parent.parent == Path(root)
    assert latest_model(root, {WEBCAM_PREPROCESSING}) is None

    # 좌표가 바뀌면 데이터 버전도 바뀐다
    np.save(rows[0]["path"], np.load(rows[0]["path"]) + 1)
    assert dataset_version(read_manifest(manifest)) != meta["dataset_version"]


def test_folder_training(config, tmp_path):  # TC-011
    from src.train import SignLanguageTrainer
    rng = np.random.default_rng(0)
    for label in "가나다":
        (tmp_path / "raw" / label).mkdir(parents=True)
        for i in range(5):
            np.save(tmp_path / "raw" / label / f"{i}.npy", rng.random((30, 225), np.float32))
    folder = Path(SignLanguageTrainer(config).run_folder(str(tmp_path / "raw")))
    for name in ("sign_language_model.h5", "label_encoder.pkl", "preprocessor.pkl", "classes.txt", "metadata.json"):
        assert (folder / name).exists()
    assert differences(read_metadata(folder), config, WEBCAM_PREPROCESSING) == []
    config["mediapipe"]["use_holistic"] = False
    with pytest.raises(SystemExit):
        SignLanguageTrainer(config).run_folder(str(tmp_path / "raw"))


def test_inference_refuses_before_opening_camera(config, tmp_path, monkeypatch):  # TC-014
    pytest.importorskip("mediapipe")
    import src.inference as inference
    monkeypatch.setattr(inference.cv2, "VideoCapture", lambda *_: pytest.fail("카메라를 열었습니다"))
    write_metadata(tmp_path, config, "segment-sequence-v0")
    with pytest.raises(SystemExit, match="전처리 버전"):
        inference.SignLanguageInference(config, str(tmp_path / "sign_language_model.h5"))
    write_metadata(tmp_path, config, SEGMENT_PREPROCESSING["sequence"])
    config["mediapipe"]["use_holistic"] = False
    with pytest.raises(SystemExit, match="추출 모드"):
        inference.SignLanguageInference(config, str(tmp_path / "sign_language_model.h5"))
