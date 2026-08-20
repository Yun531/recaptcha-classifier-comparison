"""디스크 입출력: 이미지 로딩, 스테이징, 아티팩트, 제출 CSV.

아티팩트는 FittedModel 의 필드와 1:1 로 대응한다. cv2 검출기는 설정에서 다시
만들 수 있으므로 저장하지 않는다.
"""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

from recaptcha_matcher.config import ExperimentConfig, dump_config, load_config
from recaptcha_matcher.features import create_keypoint_detector
from recaptcha_matcher.model import FittedModel

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

_CSV_ENCODING = "utf-8-sig"
_CONFIG_FILE = "config.yaml"
_CODEBOOK_FILE = "codebook.npy"
_STANDARDIZER_FILE = "standardizer.joblib"
_PROJECTOR_FILE = "projector.joblib"
_EMBEDDINGS_FILE = "embeddings.npy"
_LABELS_FILE = "labels.npy"
_CLASS_NAMES_FILE = "class_names.json"

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LabeledImages:
    paths: list[Path]
    images: list[np.ndarray]
    labels: list[str]

    def __len__(self) -> int:
        return len(self.images)


def collect_image_paths(root: str | Path) -> list[Path]:
    """정렬된 이미지 경로 목록. 정렬은 실행 간 산출물 순서를 고정한다."""
    directory = Path(root)
    if not directory.is_dir():
        raise NotADirectoryError(f"이미지 디렉터리를 찾을 수 없다: {directory}")
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def load_image(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"이미지를 읽을 수 없다: {path}")
    return image


def load_labeled_images(root: str | Path) -> LabeledImages:
    """상위 폴더 이름을 클래스명으로 삼아 이미지를 읽는다."""
    paths = collect_image_paths(root)
    if not paths:
        raise ValueError(f"이미지가 없다: {root}")
    images = [load_image(path) for path in paths]
    labels = [path.parent.name for path in paths]
    _logger.info("이미지 %d장, 클래스 %d개 로딩", len(images), len(set(labels)))
    return LabeledImages(paths=paths, images=images, labels=labels)


def stage_directory(source: str | Path, target: str | Path) -> Path:
    """원격 마운트를 로컬로 복사한다.

    Colab 에서 드라이브를 직접 읽으면 이미지마다 네트워크 왕복이 생긴다.
    """
    source_path, target_path = Path(source), Path(target)
    if target_path.exists():
        shutil.rmtree(target_path)
    shutil.copytree(source_path, target_path)
    _logger.info("스테이징 완료: %s -> %s", source_path, target_path)
    return target_path


def save_model(model: FittedModel, folder: str | Path) -> Path:
    directory = Path(folder)
    directory.mkdir(parents=True, exist_ok=True)

    dump_config(model.config, directory / _CONFIG_FILE)
    np.save(directory / _CODEBOOK_FILE, model.codebook)
    np.save(directory / _EMBEDDINGS_FILE, model.embeddings)
    np.save(directory / _LABELS_FILE, model.labels)
    joblib.dump(model.standardizer, directory / _STANDARDIZER_FILE)
    joblib.dump(model.projector, directory / _PROJECTOR_FILE)
    (directory / _CLASS_NAMES_FILE).write_text(
        json.dumps(model.class_names, ensure_ascii=False), encoding="utf-8"
    )
    _logger.info("모델 저장 완료: %s", directory)
    return directory


def load_model(folder: str | Path) -> FittedModel:
    directory = Path(folder)
    config = load_config(directory / _CONFIG_FILE)
    _logger.info("모델 로딩: %s (설정 %s)", directory, config.name)
    return FittedModel(
        config=config,
        codebook=np.load(directory / _CODEBOOK_FILE),
        standardizer=joblib.load(directory / _STANDARDIZER_FILE),
        projector=joblib.load(directory / _PROJECTOR_FILE),
        embeddings=np.load(directory / _EMBEDDINGS_FILE),
        labels=np.load(directory / _LABELS_FILE),
        class_names=json.loads((directory / _CLASS_NAMES_FILE).read_text(encoding="utf-8")),
        detector=create_keypoint_detector(config.keypoint),
    )


def saved_config(folder: str | Path) -> ExperimentConfig:
    return load_config(Path(folder) / _CONFIG_FILE)


def write_submission(rows: Sequence[Sequence[str]], path: str | Path) -> Path:
    """헤더 없는 CSV. 첫 열이 파일명, 이후 열이 예측 라벨이다."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(list(rows)).to_csv(output_path, index=False, header=False, encoding=_CSV_ENCODING)
    _logger.info("예측 %d건 저장: %s", len(rows), output_path)
    return output_path
