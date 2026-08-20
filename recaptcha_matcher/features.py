"""특징 추출.

특징 종류별로 묶어 두었고, 각 공개 함수 바로 아래에 그 함수만 쓰는 보조 함수가 온다.
위에서부터 색상, 질감, 형태, 키포인트 순이다.

색상 / 질감 / 형태는 고정 길이 벡터를 돌려준다. 키포인트만 가변 개수의 디스크립터
행렬을 내놓고, codebook 단계에서 고정 길이로 집계된다.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

from recaptcha_matcher.config import (
    ColorConfig,
    ColorStrategy,
    GradientConfig,
    KeypointConfig,
    KeypointStrategy,
    TextureConfig,
)

EPSILON = 1e-8

_HUE_CHANNEL = 0
_SATURATION_CHANNEL = 1
_HUE_RANGE = [0, 180]
_SATURATION_RANGE = [0, 256]
_SPATIAL_CELL_HUE_BINS = 8
_GRAYSCALE_DIMENSIONS = 2
_ORIGINAL_SCALE = 1.0
_L1_NORM = 1


def l2_normalized(vector: np.ndarray) -> np.ndarray:
    return (vector / (np.linalg.norm(vector) + EPSILON)).astype(np.float32)


def l1_normalized(vector: np.ndarray) -> np.ndarray:
    return (vector / max(float(vector.sum()), EPSILON)).astype(np.float32)


def hsv_histogram(hsv_image: np.ndarray, config: ColorConfig) -> np.ndarray:
    """색상 특징. 전역 H/S 히스토그램, (a3 만) H-S 결합, 격자별 색조, 색상 모멘트."""
    blocks = [_hue_histogram(hsv_image, config), _saturation_histogram(hsv_image, config)]
    if config.strategy is ColorStrategy.HSV_JOINT_HISTOGRAM:
        blocks.append(_hue_saturation_histogram(hsv_image, config))
    blocks.append(_spatial_hue_histogram(hsv_image, config.spatial_grid))
    blocks.append(_color_moments(hsv_image))
    return l1_normalized(np.concatenate(blocks))


def _hue_histogram(hsv_image: np.ndarray, config: ColorConfig) -> np.ndarray:
    return cv2.calcHist([hsv_image], [_HUE_CHANNEL], None, [config.hue_bins], _HUE_RANGE).flatten()


def _saturation_histogram(hsv_image: np.ndarray, config: ColorConfig) -> np.ndarray:
    return cv2.calcHist(
        [hsv_image], [_SATURATION_CHANNEL], None, [config.saturation_bins], _SATURATION_RANGE
    ).flatten()


def _hue_saturation_histogram(hsv_image: np.ndarray, config: ColorConfig) -> np.ndarray:
    return cv2.calcHist(
        [hsv_image],
        [_HUE_CHANNEL, _SATURATION_CHANNEL],
        None,
        [config.joint_hue_bins, config.joint_saturation_bins],
        _HUE_RANGE + _SATURATION_RANGE,
    ).flatten()


def _spatial_hue_histogram(hsv_image: np.ndarray, grid: int) -> np.ndarray:
    """이미지를 격자로 나눠 칸마다 색조 히스토그램을 구하고 이어 붙인다."""
    height, width = hsv_image.shape[:2]
    cell_height, cell_width = height // grid, width // grid
    if cell_height == 0 or cell_width == 0:
        return np.empty(0, dtype=np.float32)

    histograms = []
    for row in range(grid):
        top = row * cell_height
        for column in range(grid):
            left = column * cell_width
            cell = hsv_image[top : top + cell_height, left : left + cell_width]
            histograms.append(_cell_hue_histogram(cell))
    return np.concatenate(histograms)


def _cell_hue_histogram(cell: np.ndarray) -> np.ndarray:
    return cv2.calcHist(
        [cell], [_HUE_CHANNEL], None, [_SPATIAL_CELL_HUE_BINS], _HUE_RANGE
    ).flatten()


def _color_moments(hsv_image: np.ndarray) -> np.ndarray:
    moments = []
    for channel in cv2.split(hsv_image):
        moments.extend([np.mean(channel), np.std(channel)])
    return np.asarray(moments, dtype=np.float32)


def lbp_histogram(gray_image: np.ndarray, config: TextureConfig) -> np.ndarray:
    """질감 특징. Local Binary Pattern 코드의 정규화 히스토그램."""
    codes = local_binary_pattern(
        gray_image, config.neighbors, config.radius, method=config.method.value
    )
    bin_count = config.method.bin_count(config.neighbors)
    histogram, _ = np.histogram(codes, bins=np.arange(bin_count + 1), density=True)
    return histogram.astype(np.float32)


def hog_descriptor(gray_image: np.ndarray, config: GradientConfig) -> np.ndarray:
    """형태 특징. 기울기 방향 히스토그램."""
    if gray_image.ndim != _GRAYSCALE_DIMENSIONS:
        raise ValueError("HOG 특징은 2차원 그레이스케일 이미지를 입력으로 받는다")
    descriptor = hog(
        gray_image,
        orientations=config.orientations,
        pixels_per_cell=config.pixels_per_cell,
        cells_per_block=config.cells_per_block,
        feature_vector=True,
    )
    return descriptor.astype(np.float32)


def create_keypoint_detector(config: KeypointConfig) -> cv2.SIFT:
    return cv2.SIFT_create(
        nfeatures=config.max_features,
        contrastThreshold=config.contrast_threshold,
        edgeThreshold=config.edge_threshold,
    )


def sift_descriptors(
    gray_image: np.ndarray, detector: cv2.SIFT, config: KeypointConfig
) -> np.ndarray | None:
    """키포인트 특징. 여러 배율의 디스크립터를 쌓는다. 특징점이 없으면 None."""
    collected = []
    for scale in config.scales:
        descriptors = _descriptors_at_scale(gray_image, detector, scale, config)
        if descriptors is not None:
            collected.append(descriptors)

    if not collected:
        return None
    return np.vstack(collected)


def _descriptors_at_scale(
    gray_image: np.ndarray, detector: cv2.SIFT, scale: float, config: KeypointConfig
) -> np.ndarray | None:
    _, descriptors = detector.detectAndCompute(_rescaled(gray_image, scale), None)
    if descriptors is None:
        return None
    if config.strategy is KeypointStrategy.ROOT_SIFT:
        return _hellinger_scaled(descriptors.astype(np.float32))
    return descriptors.astype(np.float32)


def _rescaled(gray_image: np.ndarray, scale: float) -> np.ndarray:
    if scale == _ORIGINAL_SCALE:
        return gray_image
    return cv2.resize(gray_image, None, fx=scale, fy=scale)


def _hellinger_scaled(descriptors: np.ndarray) -> np.ndarray:
    """RootSIFT. L1 정규화 후 제곱근을 취해 Hellinger 거리를 유클리드 거리로 바꾼다."""
    l1_norms = np.linalg.norm(descriptors, ord=_L1_NORM, axis=1, keepdims=True)
    return np.sqrt(descriptors / (l1_norms + EPSILON)).astype(np.float32)
