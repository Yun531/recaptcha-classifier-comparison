"""클러스터 수 x PCA 차원 x KNN 이웃 수 그리드 서치"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import logging
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from recaptcha_matcher.config import ExperimentConfig, load_config
from recaptcha_matcher.model import FittedModel, fit_model
from recaptcha_matcher.storage import load_labeled_images

_DEFAULT_CLUSTERS = (64, 96, 128)
_DEFAULT_DIMENSIONS = (96, 128, 160)
_DEFAULT_NEIGHBORS = (3, 5, 7)
_CROSS_VALIDATION_FOLDS = 5

_logger = logging.getLogger("grid_search")


def main() -> int:
    arguments = _parse_arguments()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    base_config = load_config(arguments.config)
    dataset = load_labeled_images(arguments.images)

    best = max(
        _evaluate_grid(base_config, dataset.images, dataset.labels, arguments),
        key=lambda outcome: outcome[-1],
    )
    _logger.info("최적 조합: 클러스터 %d, 차원 %d, k %d, CV %.4f", *best)
    return 0


def _evaluate_grid(
    base_config: ExperimentConfig,
    images: list[np.ndarray],
    raw_labels: list[str],
    arguments: argparse.Namespace,
) -> list[tuple[int, int, int, float]]:
    outcomes = []
    for clusters, dimensions in itertools.product(arguments.clusters, arguments.dimensions):
        model = _model_for(base_config, clusters, dimensions, images, raw_labels)
        embeddings, labels = model.embeddings, model.labels
        for k in arguments.neighbors:
            accuracy = _cross_validated_accuracy(embeddings, labels, k, base_config)
            _logger.info(
                "클러스터 %3d, 차원 %3d, k %d -> CV %.4f", clusters, dimensions, k, accuracy
            )
            outcomes.append((clusters, dimensions, k, accuracy))
    return outcomes


def _model_for(
    base_config: ExperimentConfig,
    clusters: int,
    dimensions: int,
    images: list[np.ndarray],
    raw_labels: list[str],
) -> FittedModel:
    config = dataclasses.replace(
        base_config,
        codebook=dataclasses.replace(base_config.codebook, clusters=clusters),
        reducer=dataclasses.replace(base_config.reducer, dimensions=dimensions),
    )
    return fit_model(images, raw_labels, config)


def _cross_validated_accuracy(
    embeddings: np.ndarray, labels: np.ndarray, k: int, config: ExperimentConfig
) -> float:
    pipeline = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(
            n_neighbors=k, metric=config.neighbors.metric, weights=config.neighbors.weights
        ),
    )
    folds = StratifiedKFold(
        n_splits=_CROSS_VALIDATION_FOLDS, shuffle=True, random_state=config.seed
    )
    return float(cross_val_score(pipeline, embeddings, labels, cv=folds).mean())


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="특징 공간 하이퍼파라미터 그리드 서치")
    parser.add_argument("--config", required=True, type=Path, help="기준이 되는 실험 설정")
    parser.add_argument("--images", required=True, type=Path, help="학습 이미지 루트")
    parser.add_argument("--clusters", type=int, nargs="+", default=list(_DEFAULT_CLUSTERS))
    parser.add_argument("--dimensions", type=int, nargs="+", default=list(_DEFAULT_DIMENSIONS))
    parser.add_argument("--neighbors", type=int, nargs="+", default=list(_DEFAULT_NEIGHBORS))
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
