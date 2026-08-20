"""세 가지 실행 경로: 학습, 평가, 제출.

원본의 train_pipeline / eval_pipeline / task1_pipeline / task2_pipeline 에 대응한다.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from recaptcha_matcher.config import ExperimentConfig
from recaptcha_matcher.ensemble import report_ensemble_accuracy
from recaptcha_matcher.model import classify, fit_model, retrieve
from recaptcha_matcher.storage import (
    collect_image_paths,
    load_image,
    load_labeled_images,
    load_model,
    save_model,
    write_submission,
)

_PERCENT = 100.0
_LABEL_COLUMN_WIDTH = 16

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvaluationReport:
    per_class_hits: dict[str, list[int]]

    @property
    def overall_accuracy(self) -> float:
        outcomes = [hit for hits in self.per_class_hits.values() for hit in hits]
        if not outcomes:
            return 0.0
        return sum(outcomes) / len(outcomes)

    def accuracy_of(self, class_name: str) -> float:
        hits = self.per_class_hits[class_name]
        return sum(hits) / len(hits)


def run_training(
    config: ExperimentConfig,
    image_dir: str | Path,
    model_dir: str | Path,
    with_ensemble_report: bool = False,
) -> Path:
    _logger.info("학습 시작: 설정 %s", config.name)
    dataset = load_labeled_images(image_dir)
    model = fit_model(dataset.images, dataset.labels, config)

    if with_ensemble_report:
        report_ensemble_accuracy(
            model.embeddings, model.labels, model.class_names, config.neighbors, config.seed
        )
    return save_model(model, model_dir)


def run_evaluation(model_dir: str | Path, eval_dir: str | Path) -> EvaluationReport:
    model = load_model(model_dir)
    paths = collect_image_paths(eval_dir)
    predictions = classify([load_image(path) for path in paths], model)

    per_class_hits: dict[str, list[int]] = defaultdict(list)
    for path, predicted in zip(paths, predictions, strict=True):
        expected = path.parent.name
        per_class_hits[expected].append(int(predicted == expected))

    report = EvaluationReport(per_class_hits=dict(per_class_hits))
    _log_report(report)
    return report


def run_top1_submission(
    model_dir: str | Path, input_dir: str | Path, output_csv: str | Path
) -> Path:
    model = load_model(model_dir)
    paths = collect_image_paths(input_dir)
    predictions = classify([load_image(path) for path in paths], model)
    rows = [[path.name, label] for path, label in zip(paths, predictions, strict=True)]
    return write_submission(rows, output_csv)


def run_topk_submission(
    model_dir: str | Path, input_dir: str | Path, output_csv: str | Path, top_k: int
) -> Path:
    model = load_model(model_dir)
    paths = collect_image_paths(input_dir)
    retrieved = retrieve([load_image(path) for path in paths], model, top_k)
    rows = [[path.name, *labels] for path, labels in zip(paths, retrieved, strict=True)]
    return write_submission(rows, output_csv)


def _log_report(report: EvaluationReport) -> None:
    _logger.info("클래스별 정확도")
    for class_name in sorted(report.per_class_hits):
        _logger.info(
            "  %-*s %.1f%% (%d건)",
            _LABEL_COLUMN_WIDTH,
            class_name,
            report.accuracy_of(class_name) * _PERCENT,
            len(report.per_class_hits[class_name]),
        )
    _logger.info("전체 정확도 %.3f", report.overall_accuracy)
