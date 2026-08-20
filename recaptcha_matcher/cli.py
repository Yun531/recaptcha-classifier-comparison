"""명령행 진입점.

    recaptcha-matcher train    --config configs/a2.yaml --images DIR --model-dir DIR
    recaptcha-matcher evaluate --model-dir DIR --images DIR
    recaptcha-matcher submit   --model-dir DIR --images DIR --output CSV --task top1
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from recaptcha_matcher.config import load_config
from recaptcha_matcher.pipelines import (
    run_evaluation,
    run_top1_submission,
    run_topk_submission,
    run_training,
)
from recaptcha_matcher.storage import stage_directory

_LOG_FORMAT = "[%(levelname)s] %(name)s - %(message)s"
_DEFAULT_TOP_K = 10
_TOP1 = "top1"
_TOPK = "topk"


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    arguments = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if arguments.verbose else logging.INFO, format=_LOG_FORMAT
    )
    arguments.handler(arguments)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="recaptcha-matcher", description="reCAPTCHA 이미지 매처"
    )
    parser.add_argument("--verbose", action="store_true", help="디버그 로그 출력")
    subparsers = parser.add_subparsers(dest="command", required=True)

    _add_train_parser(subparsers)
    _add_evaluate_parser(subparsers)
    _add_submit_parser(subparsers)
    return parser


def _add_train_parser(subparsers: argparse._SubParsersAction) -> None:
    train = subparsers.add_parser("train", help="특징 공간을 학습하고 아티팩트를 저장한다")
    train.add_argument("--config", required=True, type=Path, help="실험 설정 YAML")
    train.add_argument(
        "--images", required=True, type=Path, help="클래스별 폴더를 담은 학습 이미지 루트"
    )
    train.add_argument("--model-dir", required=True, type=Path, help="아티팩트 출력 디렉터리")
    train.add_argument("--stage-dir", type=Path, help="원격 마운트를 복사해 둘 로컬 경로")
    train.add_argument(
        "--ensemble-report", action="store_true", help="스태킹 앙상블 검증 리포트 출력"
    )
    train.set_defaults(handler=_run_train)


def _add_evaluate_parser(subparsers: argparse._SubParsersAction) -> None:
    evaluate = subparsers.add_parser("evaluate", help="클래스별/전체 정확도를 보고한다")
    evaluate.add_argument("--model-dir", required=True, type=Path)
    evaluate.add_argument(
        "--images", required=True, type=Path, help="클래스별 폴더를 담은 평가 루트"
    )
    evaluate.add_argument("--stage-dir", type=Path)
    evaluate.set_defaults(handler=_run_evaluate)


def _add_submit_parser(subparsers: argparse._SubParsersAction) -> None:
    submit = subparsers.add_parser("submit", help="제출용 CSV 를 생성한다")
    submit.add_argument("--model-dir", required=True, type=Path)
    submit.add_argument("--images", required=True, type=Path, help="질의 이미지 루트")
    submit.add_argument("--output", required=True, type=Path, help="출력 CSV 경로")
    submit.add_argument("--task", choices=[_TOP1, _TOPK], default=_TOP1)
    submit.add_argument("--top-k", type=int, default=_DEFAULT_TOP_K)
    submit.add_argument("--stage-dir", type=Path)
    submit.set_defaults(handler=_run_submit)


def _run_train(arguments: argparse.Namespace) -> None:
    run_training(
        config=load_config(arguments.config),
        image_dir=_resolved_images(arguments),
        model_dir=arguments.model_dir,
        with_ensemble_report=arguments.ensemble_report,
    )


def _run_evaluate(arguments: argparse.Namespace) -> None:
    run_evaluation(model_dir=arguments.model_dir, eval_dir=_resolved_images(arguments))


def _run_submit(arguments: argparse.Namespace) -> None:
    images = _resolved_images(arguments)
    if arguments.task == _TOP1:
        run_top1_submission(arguments.model_dir, images, arguments.output)
        return
    run_topk_submission(arguments.model_dir, images, arguments.output, arguments.top_k)


def _resolved_images(arguments: argparse.Namespace) -> Path:
    if arguments.stage_dir is None:
        return arguments.images
    return stage_directory(arguments.images, arguments.stage_dir)


if __name__ == "__main__":
    raise SystemExit(main())
