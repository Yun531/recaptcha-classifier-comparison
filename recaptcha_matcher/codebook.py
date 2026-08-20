"""시각 단어 코드북 학습과 SIFT 디스크립터 집계."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans

from recaptcha_matcher.config import CodebookConfig, CodebookStrategy
from recaptcha_matcher.features import EPSILON

_MINI_BATCH_SIZE = 2048

_logger = logging.getLogger(__name__)


def fit_codebook(
    descriptor_batches: Sequence[np.ndarray], config: CodebookConfig, seed: int
) -> np.ndarray | None:
    """디스크립터 모음을 군집화해 코드북을 만든다. 입력이 없으면 None."""
    descriptors = _sampled_descriptors(descriptor_batches, config.max_descriptors, seed)
    if descriptors is None:
        _logger.warning("디스크립터가 없어 코드북 학습을 건너뛴다")
        return None

    _logger.info("클러스터링 입력 크기: %s", descriptors.shape)
    kmeans = MiniBatchKMeans(
        n_clusters=config.clusters,
        batch_size=_MINI_BATCH_SIZE,
        max_iter=config.max_iterations,
        n_init="auto",
        random_state=seed,
    )
    kmeans.fit(descriptors)
    return np.asarray(kmeans.cluster_centers_, dtype=np.float32)


def aggregate(
    descriptors: np.ndarray | None, codebook: np.ndarray, config: CodebookConfig
) -> np.ndarray:
    """개수가 제각각인 디스크립터를 코드북 기준으로 요약해 고정 길이 벡터로 만든다."""
    if codebook is None:
        raise RuntimeError("코드북이 학습되지 않았다")
    if descriptors is None or len(descriptors) == 0:
        return np.zeros(_vector_length(codebook, config), dtype=np.float32)

    descriptors = descriptors.astype(np.float32)
    nearest_words = cdist(descriptors, codebook).argmin(axis=1)
    if config.strategy is CodebookStrategy.VLAD:
        return _residual_vector(descriptors, codebook, nearest_words)
    return _word_histogram(nearest_words, config.clusters)


def _word_histogram(nearest_words: np.ndarray, clusters: int) -> np.ndarray:
    """BoW: 시각 단어 출현 빈도 히스토그램 (L1 정규화)."""

    histogram = np.bincount(nearest_words, minlength=clusters).astype(np.float32)
    return (histogram / max(float(histogram.sum()), EPSILON)).astype(np.float32)


def _residual_vector(
    descriptors: np.ndarray, codebook: np.ndarray, nearest_words: np.ndarray
) -> np.ndarray:
    """VLAD: 클러스터별 잔차(Residual)를 누적하여 N×M 차원으로 펼친 뒤 L2 정규화"""

    residuals = np.zeros_like(codebook, dtype=np.float32)
    np.add.at(residuals, nearest_words, descriptors - codebook[nearest_words])
    flattened = residuals.ravel()
    return (flattened / (np.linalg.norm(flattened) + EPSILON)).astype(np.float32)


def _vector_length(codebook: np.ndarray, config: CodebookConfig) -> int:
    if config.strategy is CodebookStrategy.VLAD:
        return int(codebook.shape[0] * codebook.shape[1])
    return config.clusters


def _sampled_descriptors(
    descriptor_batches: Sequence[np.ndarray], max_descriptors: int, seed: int
) -> np.ndarray | None:
    """군집화 입력이 지나치게 커지지 않도록 상한을 넘으면 무작위로 뽑는다."""
    if not descriptor_batches:
        return None
    stacked = np.vstack(descriptor_batches).astype(np.float32)
    if len(stacked) <= max_descriptors:
        return stacked
    generator = np.random.default_rng(seed)
    return stacked[generator.choice(len(stacked), max_descriptors, replace=False)]
