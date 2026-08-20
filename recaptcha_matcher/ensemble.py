"""스태킹 앙상블 검증 리포트."""

from __future__ import annotations

import logging

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight

from recaptcha_matcher.config import NeighborConfig

_VALIDATION_RATIO = 0.2
_CROSS_VALIDATION_FOLDS = 5
_FOREST_TREES = 100
_FOREST_MAX_DEPTH = 8
_FOREST_MIN_SAMPLES_SPLIT = 5
_LOGISTIC_MAX_ITERATIONS = 2000
_ELASTIC_NET_RATIO = 0.5
_REPORT_DIGITS = 4

_logger = logging.getLogger(__name__)


def report_ensemble_accuracy(
    embeddings: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    neighbors: NeighborConfig,
    seed: int,
) -> None:
    train_x, validation_x, train_y, validation_y = train_test_split(
        embeddings, labels, test_size=_VALIDATION_RATIO, stratify=labels, random_state=seed
    )
    folds = StratifiedKFold(n_splits=_CROSS_VALIDATION_FOLDS, shuffle=True, random_state=seed)
    base_models = _calibrated_base_models(train_y, folds, seed)

    for name, model in base_models.items():
        model.fit(train_x, train_y)
        accuracy = accuracy_score(validation_y, model.predict(validation_x))
        _logger.info("%s 정확도 %.4f", name, accuracy)

    stack = _stacking_classifier(base_models, folds, neighbors).fit(train_x, train_y)
    predictions = stack.predict(validation_x)
    _logger.info("스태킹 정확도 %.4f", accuracy_score(validation_y, predictions))
    _logger.info(
        "\n%s",
        classification_report(
            validation_y, predictions, target_names=class_names, digits=_REPORT_DIGITS
        ),
    )


def _calibrated_base_models(
    train_y: np.ndarray, folds: StratifiedKFold, seed: int
) -> dict[str, CalibratedClassifierCV]:
    weights = _balanced_class_weights(train_y)
    estimators = {
        "svm": SVC(
            probability=True, kernel="rbf", gamma="scale", class_weight=weights, random_state=seed
        ),
        "rf": RandomForestClassifier(
            n_estimators=_FOREST_TREES,
            max_depth=_FOREST_MAX_DEPTH,
            min_samples_split=_FOREST_MIN_SAMPLES_SPLIT,
            class_weight=weights,
            random_state=seed,
        ),
        "lr": LogisticRegression(
            max_iter=_LOGISTIC_MAX_ITERATIONS,
            solver="saga",
            penalty="elasticnet",
            l1_ratio=_ELASTIC_NET_RATIO,
            class_weight=weights,
            random_state=seed,
        ),
    }
    return {
        name: CalibratedClassifierCV(estimator, cv=folds, method="sigmoid")
        for name, estimator in estimators.items()
    }


def _stacking_classifier(
    base_models: dict[str, CalibratedClassifierCV],
    folds: StratifiedKFold,
    neighbors: NeighborConfig,
) -> StackingClassifier:
    meta_estimator = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(
            n_neighbors=neighbors.k, metric=neighbors.metric, weights=neighbors.weights
        ),
    )
    return StackingClassifier(
        estimators=list(base_models.items()),
        final_estimator=meta_estimator,
        cv=folds,
        passthrough=True,
    )


def _balanced_class_weights(train_y: np.ndarray) -> dict[int, float]:
    classes = np.unique(train_y)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=train_y)
    return dict(zip(classes, weights, strict=True))
