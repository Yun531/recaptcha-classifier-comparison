"""실험 설정 스키마와 YAML 로더."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import yaml

_UNIFORM_EXTRA_BINS = 2


class PreprocessStrategy(str, Enum):
    CLAHE_BILATERAL = "clahe_bilateral"
    CLAHE_NLMEANS_GRAYWORLD = "clahe_nlmeans_grayworld"


class ColorStrategy(str, Enum):
    HSV_HISTOGRAM = "hsv_histogram"
    HSV_JOINT_HISTOGRAM = "hsv_joint_histogram"


class TextureMethod(str, Enum):
    DEFAULT = "default"
    UNIFORM = "uniform"

    def bin_count(self, neighbors: int) -> int:
        if self is TextureMethod.UNIFORM:
            return neighbors + _UNIFORM_EXTRA_BINS
        return 2**neighbors


class KeypointStrategy(str, Enum):
    SIFT = "sift"
    ROOT_SIFT = "root_sift"


class CodebookStrategy(str, Enum):
    BAG_OF_WORDS = "bag_of_words"
    VLAD = "vlad"


@dataclass(frozen=True)
class PreprocessConfig:
    strategy: PreprocessStrategy
    resize: tuple[int, int]
    clahe_clip_limit: float


@dataclass(frozen=True)
class ColorConfig:
    strategy: ColorStrategy
    hue_bins: int
    saturation_bins: int
    spatial_grid: int
    joint_hue_bins: int = 0
    joint_saturation_bins: int = 0


@dataclass(frozen=True)
class TextureConfig:
    method: TextureMethod
    radius: int
    neighbors: int


@dataclass(frozen=True)
class GradientConfig:
    orientations: int
    pixels_per_cell: tuple[int, int]
    cells_per_block: tuple[int, int]


@dataclass(frozen=True)
class KeypointConfig:
    strategy: KeypointStrategy
    max_features: int
    contrast_threshold: float
    edge_threshold: int
    scales: tuple[float, ...]


@dataclass(frozen=True)
class CodebookConfig:
    strategy: CodebookStrategy
    clusters: int
    max_descriptors: int
    max_iterations: int


@dataclass(frozen=True)
class ReducerConfig:
    dimensions: int
    whiten: bool


@dataclass(frozen=True)
class NeighborConfig:
    k: int
    metric: str
    weights: str


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    seed: int
    preprocess: PreprocessConfig
    color: ColorConfig
    texture: TextureConfig
    gradient: GradientConfig
    keypoint: KeypointConfig
    codebook: CodebookConfig
    reducer: ReducerConfig
    neighbors: NeighborConfig


def load_config(path: str | Path) -> ExperimentConfig:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"설정 파일 형식이 올바르지 않다: {path}")
    return build_config(document)


def build_config(document: dict[str, Any]) -> ExperimentConfig:
    return ExperimentConfig(
        name=_require(document, "name"),
        seed=document.get("seed", 0),
        preprocess=_preprocess_of(_require(document, "preprocess")),
        color=_color_of(_require(document, "color")),
        texture=_texture_of(_require(document, "texture")),
        gradient=_gradient_of(_require(document, "gradient")),
        keypoint=_keypoint_of(_require(document, "keypoint")),
        codebook=_codebook_of(_require(document, "codebook")),
        reducer=_reducer_of(_require(document, "reducer")),
        neighbors=_neighbors_of(_require(document, "neighbors")),
    )


def dump_config(config: ExperimentConfig, path: str | Path) -> None:
    """학습 시점 설정을 아티팩트와 함께 남긴다."""
    document = yaml.safe_dump(_as_document(config), allow_unicode=True, sort_keys=False)
    Path(path).write_text(document, encoding="utf-8")


def _require(document: dict[str, Any], key: str) -> Any:
    if key not in document:
        raise KeyError(f"설정에 '{key}' 항목이 없다")
    return document[key]


def _preprocess_of(section: dict[str, Any]) -> PreprocessConfig:
    return PreprocessConfig(
        strategy=PreprocessStrategy(section["strategy"]),
        resize=tuple(section["resize"]),
        clahe_clip_limit=float(section["clahe_clip_limit"]),
    )


def _color_of(section: dict[str, Any]) -> ColorConfig:
    return ColorConfig(
        strategy=ColorStrategy(section["strategy"]),
        hue_bins=section["hue_bins"],
        saturation_bins=section["saturation_bins"],
        spatial_grid=section["spatial_grid"],
        joint_hue_bins=section.get("joint_hue_bins", 0),
        joint_saturation_bins=section.get("joint_saturation_bins", 0),
    )


def _texture_of(section: dict[str, Any]) -> TextureConfig:
    return TextureConfig(
        method=TextureMethod(section["method"]),
        radius=section["radius"],
        neighbors=section["neighbors"],
    )


def _gradient_of(section: dict[str, Any]) -> GradientConfig:
    return GradientConfig(
        orientations=section["orientations"],
        pixels_per_cell=tuple(section["pixels_per_cell"]),
        cells_per_block=tuple(section["cells_per_block"]),
    )


def _keypoint_of(section: dict[str, Any]) -> KeypointConfig:
    return KeypointConfig(
        strategy=KeypointStrategy(section["strategy"]),
        max_features=section["max_features"],
        contrast_threshold=float(section["contrast_threshold"]),
        edge_threshold=section["edge_threshold"],
        scales=tuple(float(scale) for scale in section["scales"]),
    )


def _codebook_of(section: dict[str, Any]) -> CodebookConfig:
    return CodebookConfig(
        strategy=CodebookStrategy(section["strategy"]),
        clusters=section["clusters"],
        max_descriptors=section["max_descriptors"],
        max_iterations=section["max_iterations"],
    )


def _reducer_of(section: dict[str, Any]) -> ReducerConfig:
    return ReducerConfig(dimensions=section["dimensions"], whiten=bool(section["whiten"]))


def _neighbors_of(section: dict[str, Any]) -> NeighborConfig:
    return NeighborConfig(k=section["k"], metric=section["metric"], weights=section["weights"])


def _as_document(config: ExperimentConfig) -> dict[str, Any]:
    return {
        "name": config.name,
        "seed": config.seed,
        "preprocess": {
            "strategy": config.preprocess.strategy.value,
            "resize": list(config.preprocess.resize),
            "clahe_clip_limit": config.preprocess.clahe_clip_limit,
        },
        "color": {
            "strategy": config.color.strategy.value,
            "hue_bins": config.color.hue_bins,
            "saturation_bins": config.color.saturation_bins,
            "spatial_grid": config.color.spatial_grid,
            "joint_hue_bins": config.color.joint_hue_bins,
            "joint_saturation_bins": config.color.joint_saturation_bins,
        },
        "texture": {
            "method": config.texture.method.value,
            "radius": config.texture.radius,
            "neighbors": config.texture.neighbors,
        },
        "gradient": {
            "orientations": config.gradient.orientations,
            "pixels_per_cell": list(config.gradient.pixels_per_cell),
            "cells_per_block": list(config.gradient.cells_per_block),
        },
        "keypoint": {
            "strategy": config.keypoint.strategy.value,
            "max_features": config.keypoint.max_features,
            "contrast_threshold": config.keypoint.contrast_threshold,
            "edge_threshold": config.keypoint.edge_threshold,
            "scales": list(config.keypoint.scales),
        },
        "codebook": {
            "strategy": config.codebook.strategy.value,
            "clusters": config.codebook.clusters,
            "max_descriptors": config.codebook.max_descriptors,
            "max_iterations": config.codebook.max_iterations,
        },
        "reducer": {"dimensions": config.reducer.dimensions, "whiten": config.reducer.whiten},
        "neighbors": {
            "k": config.neighbors.k,
            "metric": config.neighbors.metric,
            "weights": config.neighbors.weights,
        },
    }
