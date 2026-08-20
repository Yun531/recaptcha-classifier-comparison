"""전처리.

모든 전략이 '화질 보정 → HSV 변환 및 명도 평활화 → 리사이즈' 순서를 따르며,
달라지는 부분은 보정 방식과 보간 방식뿐이다.
"""

from __future__ import annotations

import cv2
import numpy as np

from recaptcha_matcher.config import PreprocessConfig, PreprocessStrategy

_CLAHE_TILE_GRID = (8, 8)
_BILATERAL_DIAMETER = 5
_BILATERAL_SIGMA_COLOR = 75
_BILATERAL_SIGMA_SPACE = 75
_NLM_LUMINANCE_STRENGTH = 10
_NLM_COLOR_STRENGTH = 10
_NLM_TEMPLATE_WINDOW = 7
_NLM_SEARCH_WINDOW = 21
_MAX_INTENSITY = 255
_EPSILON = 1e-8

_INTERPOLATIONS = {
    PreprocessStrategy.CLAHE_BILATERAL: cv2.INTER_CUBIC,
    PreprocessStrategy.CLAHE_NLMEANS_GRAYWORLD: cv2.INTER_AREA,
}


def preprocess(image_bgr: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    """BGR 이미지를 설정 크기의 HSV 이미지로 변환한다."""
    enhanced = _enhanced(image_bgr, config)
    equalized = _value_equalized_hsv(enhanced)
    return cv2.resize(equalized, config.resize, interpolation=_INTERPOLATIONS[config.strategy])


def as_grayscale(hsv_image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(hsv_image, cv2.COLOR_BGR2GRAY)


def _enhanced(image_bgr: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    contrast_corrected = _clahe_luminance(image_bgr, config.clahe_clip_limit)
    if config.strategy is PreprocessStrategy.CLAHE_NLMEANS_GRAYWORLD:
        return _gray_world_balanced(_denoised(contrast_corrected))
    return _bilateral_filtered(contrast_corrected)


def _clahe_luminance(image_bgr: np.ndarray, clip_limit: float) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=_CLAHE_TILE_GRID)
    lightness, green_red, blue_yellow = cv2.split(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB))
    equalized = cv2.merge([clahe.apply(lightness), green_red, blue_yellow])
    return cv2.cvtColor(equalized, cv2.COLOR_LAB2BGR)


def _bilateral_filtered(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.bilateralFilter(
        image_bgr, _BILATERAL_DIAMETER, _BILATERAL_SIGMA_COLOR, _BILATERAL_SIGMA_SPACE
    )


def _denoised(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.fastNlMeansDenoisingColored(
        image_bgr,
        None,
        _NLM_LUMINANCE_STRENGTH,
        _NLM_COLOR_STRENGTH,
        _NLM_TEMPLATE_WINDOW,
        _NLM_SEARCH_WINDOW,
    )


def _gray_world_balanced(image_bgr: np.ndarray) -> np.ndarray:
    intensities = image_bgr.astype(np.float32)
    channel_means = np.mean(intensities, axis=(0, 1), keepdims=True)
    balanced = intensities * (np.mean(channel_means) / (channel_means + _EPSILON))
    return np.clip(balanced, 0, _MAX_INTENSITY).astype(np.uint8)


def _value_equalized_hsv(image_bgr: np.ndarray) -> np.ndarray:
    hue, saturation, value = cv2.split(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV))
    return cv2.merge([hue, saturation, cv2.equalizeHist(value)])
