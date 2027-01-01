from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from fraud_detection_ml_service.config import ServicePaths, default_service_root
from fraud_detection_ml_service.pipeline import (
    run_eda,
    run_etl,
    run_features,
    run_predict,
    run_train,
)
from fraud_detection_ml_service.runs import RunDiscoveryError


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fraud-ml",
        description="Run the fraud detection service from ETL through prediction.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--service-root",
        type=Path,
        default=default_service_root(),
        help="Fraud detection service directory containing data/.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("status", help="Show available input, ETL, feature, and model runs.")

    etl = commands.add_parser("etl", help="Validate, join, and publish the five CSV inputs.")
    etl.add_argument("--raw-dir", type=Path, help="Override the raw CSV directory.")
    etl.add_argument("--memory-limit", default="2GB")
    etl.add_argument("--threads", type=int, default=2)

    eda = commands.add_parser("eda", help="Profile the latest successful ETL output.")
    eda.add_argument("--etl-id", help="Use a specific ETL execution UUID; defaults to newest successful.")

    features = commands.add_parser("features", help="Validate temporal split and create model feature arrays.")
    features.add_argument("--etl-id", help="Use a specific ETL execution UUID; defaults to newest successful.")
    features.add_argument("--training-cutoff", type=int, default=10_437_996)
    features.add_argument("--validation-cutoff", type=int, default=12_192_842)
    features.add_argument("--overwrite", action="store_true")

    train = commands.add_parser("train", help="Train and evaluate a LightGBM baseline.")
    train.add_argument("--etl-id", help="Use a specific ETL execution UUID; defaults to newest successful.")
    train.add_argument("--rounds", type=int, default=1000)
    train.add_argument("--threads", type=int, default=1)

    predict = commands.add_parser("predict", help="Score ETL test transactions with a completed model.")
    predict.add_argument("--etl-id", help="Use a specific ETL execution UUID; defaults to newest successful.")
    predict.add_argument("--model-id", help="Use a model UUID; defaults to newest completed model.")
    predict.add_argument("--limit", type=int, default=1000, help="Rows to score; use 0 for all test rows.")

    pipeline = commands.add_parser(
        "pipeline",
        help="Run ETL, feature extraction, training, and prediction in order.",
    )
    pipeline.add_argument("--raw-dir", type=Path, help="Override the raw CSV directory.")
    pipeline.add_argument("--memory-limit", default="2GB")
    pipeline.add_argument("--etl-threads", type=int, default=2)
    pipeline.add_argument("--train-threads", type=int, default=1)
    pipeline.add_argument("--rounds", type=int, default=1000)
    pipeline.add_argument("--prediction-limit", type=int, default=1000, help="Rows to score; use 0 for all test rows.")
    pipeline.add_argument("--training-cutoff", type=int, default=10_437_996)
    pipeline.add_argument("--validation-cutoff", type=int, default=12_192_842)

    return parser


def _show_status(paths: ServicePaths) -> None:
    print(f"Service root: {paths.root}")
    print(f"Raw inputs:   {paths.raw}")
    if paths.raw.is_dir():
        expected = (
            "train_transaction.csv",
            "train_identity.csv",
            "test_transaction.csv",
            "test_identity.csv",
            "sample_submission.csv",
        )
        for filename in expected:
            print(f"  {'found' if (paths.raw / filename).is_file() else 'missing'}  {filename}")
    else:
        print("  missing data directory")

    print("\nETL executions:")
    _list_etl_executions(paths.processed / "_executions")
    print("\nFeature executions:")
    _list_directories(paths.features)
    print("\nModel executions:")
    _list_directories(paths.models / "lightgbm_baseline_temporal_70_10_20")
    print("\nNext: fraud-ml etl -> fraud-ml features -> fraud-ml train -> fraud-ml predict")


def _list_etl_executions(path: Path) -> None:
    if not path.is_dir():
        print("  (none yet)")
        return
    found = False
    for manifest_path in sorted(path.glob("*.json")):
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        status = payload.get("execution", {}).get("status", "unknown")
        print(f"  {manifest_path.stem}  [{status}]")
        found = True
    if not found:
        print("  (none yet)")


def _list_directories(path: Path, suffix: str = "") -> None:
    if not path.is_dir():
        print("  (none yet)")
        return
    if suffix:
        entries = sorted(
            item for item in path.iterdir()
            if item.is_file() and item.suffix == suffix
        )
    else:
        entries = sorted(item for item in path.iterdir() if item.is_dir())
    for entry in entries:
        print(f"  {entry.stem if suffix else entry.name}")
    if not entries:
        print("  (none yet)")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    paths = ServicePaths(args.service_root)

    try:
        if args.command == "status":
            _show_status(paths)
        elif args.command == "etl":
            run_etl(paths, raw_directory=args.raw_dir, memory_limit=args.memory_limit, threads=args.threads)
        elif args.command == "eda":
            run_eda(paths, args.etl_id)
        elif args.command == "features":
            run_features(
                paths,
                args.etl_id,
                training_cutoff=args.training_cutoff,
                validation_cutoff=args.validation_cutoff,
                overwrite=args.overwrite,
            )
        elif args.command == "train":
            run_train(paths, args.etl_id, num_boost_round=args.rounds, threads=args.threads)
        elif args.command == "predict":
            run_predict(paths, model_execution_id=args.model_id, etl_execution_id=args.etl_id, limit=args.limit)
        elif args.command == "pipeline":
            etl_id = run_etl(
                paths,
                raw_directory=args.raw_dir,
                memory_limit=args.memory_limit,
                threads=args.etl_threads,
            )
            run_features(
                paths,
                etl_id,
                training_cutoff=args.training_cutoff,
                validation_cutoff=args.validation_cutoff,
            )
            model_id = run_train(
                paths,
                etl_id,
                num_boost_round=args.rounds,
                threads=args.train_threads,
            )
            run_predict(
                paths,
                model_execution_id=model_id,
                etl_execution_id=etl_id,
                limit=args.prediction_limit,
            )
        else:
            parser.error(f"Unknown command: {args.command}")
    except (FileNotFoundError, ValueError, RuntimeError, RunDiscoveryError) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
