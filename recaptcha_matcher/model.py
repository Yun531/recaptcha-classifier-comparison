"""학습 결과와 그것을 쓰는 함수들.

학습으로 얻은 상태는 FittedModel 하나에만 담긴다. 필드가 저장 파일과 1:1 로
대응하므로 저장과 복원이 생성자 한 번으로 끝난다.

공개 함수는 넷이다.
    fit_model  학습 이미지 → FittedModel
    embed      이미지 한 장 → 임베딩 한 줄
    classify   이미지 여러 장 → 라벨 하나씩            (Task 1)
    retrieve   이미지 여러 장 → 가장 가까운 라벨 K 개  (Task 2)
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler

from recaptcha_matcher.codebook import aggregate, fit_codebook
from recaptcha_matcher.config import ExperimentConfig
from recaptcha_matcher.features import (
    create_keypoint_detector,
    hog_descriptor,
    hsv_histogram,
    l2_normalized,
    lbp_histogram,
    sift_descriptors,
)
from recaptcha_matcher.preprocessing import as_grayscale, preprocess

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FittedModel:
    """학습된 특징 공간과 라벨"""

    config: ExperimentConfig
    codebook: np.ndarray
    standardizer: StandardScaler
    projector: PCA
    embeddings: np.ndarray
    labels: np.ndarray
    class_names: list[str]
    detector: cv2.SIFT

    def label_names(self, indices: Sequence[int]) -> list[str]:
        return [self.class_names[int(index)] for index in indices]


def fit_model(
    images: Sequence[np.ndarray], raw_labels: Sequence[str], config: ExperimentConfig
) -> FittedModel:
    detector = create_keypoint_detector(config.keypoint)
    codebook = _learned_codebook(images, config, detector)
    matrix = _feature_matrix(images, config, codebook, detector)

    standardizer = StandardScaler().fit(matrix)
    scaled = standardizer.transform(matrix)
    projector = _fitted_projector(scaled, config)
    embeddings = projector.transform(scaled).astype(np.float32)

    class_names = sorted(set(raw_labels))
    _logger.info("클래스 %d개, 임베딩 %s", len(class_names), embeddings.shape)
    return FittedModel(
        config=config,
        codebook=codebook,
        standardizer=standardizer,
        projector=projector,
        embeddings=embeddings,
        labels=_label_indices(raw_labels, class_names),
        class_names=class_names,
        detector=detector,
    )


def embed(image_bgr: np.ndarray, model: FittedModel) -> np.ndarray:
    vector = _feature_vector(image_bgr, model.config, model.codebook, model.detector)
    scaled = model.standardizer.transform(vector.reshape(1, -1))
    return model.projector.transform(scaled).astype(np.float32)


def classify(images: Sequence[np.ndarray], model: FittedModel) -> list[str]:
    """Task 1. 이미지마다 KNN 분류 결과 라벨 하나."""
    neighbors = model.config.neighbors
    classifier = KNeighborsClassifier(
        n_neighbors=min(neighbors.k, len(model.embeddings)),
        metric=neighbors.metric,
        weights=neighbors.weights,
    )
    classifier.fit(model.embeddings, model.labels)
    return [model.label_names(classifier.predict(embed(image, model)))[0] for image in images]


def retrieve(images: Sequence[np.ndarray], model: FittedModel, top_k: int) -> list[list[str]]:
    """Task 2. 이미지마다 가장 가까운 학습 표본 K 개의 라벨."""
    index = NearestNeighbors(
        n_neighbors=min(top_k, len(model.embeddings)), metric=model.config.neighbors.metric
    )
    index.fit(model.embeddings)
    return [_nearest_labels(image, model, index, top_k) for image in images]


def _nearest_labels(
    image: np.ndarray, model: FittedModel, index: NearestNeighbors, top_k: int
) -> list[str]:
    _, neighbor_indices = index.kneighbors(embed(image, model))
    names = model.label_names(model.labels[neighbor_indices[0]])
    return names + [""] * (top_k - len(names))


def _feature_vector(
    image_bgr: np.ndarray, config: ExperimentConfig, codebook: np.ndarray, detector: cv2.SIFT
) -> np.ndarray:
    """색상 / 질감 / 키포인트 인코딩 / 형태 네 블록을 각각 L2 정규화한 뒤 이어 붙인다.

    블록별 정규화는 길이가 크게 다른 특징이 거리 계산을 지배하지 않게 한다.
    """
    hsv = preprocess(image_bgr, config.preprocess)
    gray = as_grayscale(hsv)
    blocks = [
        hsv_histogram(hsv, config.color),
        lbp_histogram(gray, config.texture),
        aggregate(sift_descriptors(gray, detector, config.keypoint), codebook, config.codebook),
        hog_descriptor(gray, config.gradient),
    ]
    return np.hstack([l2_normalized(block) for block in blocks]).astype(np.float32)


def _learned_codebook(
    images: Sequence[np.ndarray], config: ExperimentConfig, detector: cv2.SIFT
) -> np.ndarray | None:
    _logger.info("1/3 SIFT 디스크립터 수집")
    descriptor_batches = _collected_descriptors(images, config, detector)
    return fit_codebook(descriptor_batches, config.codebook, config.seed)


def _collected_descriptors(
    images: Sequence[np.ndarray], config: ExperimentConfig, detector: cv2.SIFT
) -> list[np.ndarray]:
    """상한에 도달하면 남은 이미지는 건너뛴다."""
    collected: list[np.ndarray] = []
    total = 0
    for image in images:
        gray = as_grayscale(preprocess(image, config.preprocess))
        descriptors = sift_descriptors(gray, detector, config.keypoint)
        if descriptors is None:
            continue
        collected.append(descriptors)
        total += len(descriptors)
        if total >= config.codebook.max_descriptors:
            break
    return collected


def _feature_matrix(
    images: Sequence[np.ndarray],
    config: ExperimentConfig,
    codebook: np.ndarray,
    detector: cv2.SIFT,
) -> np.ndarray:
    _logger.info("2/3 특징 추출 (%d장)", len(images))
    vectors = [_feature_vector(image, config, codebook, detector) for image in images]
    return np.vstack(vectors).astype(np.float32)


def _fitted_projector(scaled_matrix: np.ndarray, config: ExperimentConfig) -> PCA:
    _logger.info("3/3 표준화 및 PCA")
    sample_count, feature_count = scaled_matrix.shape
    components = min(config.reducer.dimensions, sample_count, feature_count)
    return PCA(
        n_components=components, whiten=config.reducer.whiten, random_state=config.seed
    ).fit(scaled_matrix)


def _label_indices(raw_labels: Sequence[str], class_names: list[str]) -> np.ndarray:
    index_of = {name: index for index, name in enumerate(class_names)}
    return np.asarray([index_of[label] for label in raw_labels], dtype=np.int32)
