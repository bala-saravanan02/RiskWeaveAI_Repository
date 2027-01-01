"""Evaluate a completed model on its untouched holdout partition once.

Choose the threshold from validation results before invoking this module.
For the current validation report, 0.5011055046 is the highest-recall
threshold with at least 90% precision: 97 false positives and 42.4% recall
across 59,054 rows. Confirm this workload against review-team capacity.

Run from the service directory::

    uv run python -m fraud_detection_ml_service.holdout --threshold 0.5011055046
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from fraud_detection_ml_service.config import ServicePaths, default_service_root
from fraud_detection_ml_service.modeling.feature_contract import (
    IEEE_CIS_FEATURE_CONTRACT,
)
from fraud_detection_ml_service.modeling.matrix_builder import ModelMatrixBuilder
from fraud_detection_ml_service.pipeline import SPLIT_VERSION, _load_feature_artifacts
from fraud_detection_ml_service.runs import resolve_model_directory


def holdout_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, int | float]:
    """Calculate binary classification metrics for one fixed threshold."""

    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.ndim != 1 or scores.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("labels and scores must be one-dimensional arrays of equal length.")
    if labels.size == 0 or not np.isin(labels, (0, 1)).all():
        raise ValueError("labels must be a non-empty binary array.")
    if np.unique(labels).size != 2:
        raise ValueError("Holdout labels must contain both classes.")
    if not np.isfinite(scores).all() or np.any(scores < 0.0) or np.any(scores > 1.0):
        raise ValueError("scores must be finite probabilities between zero and one.")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0.0 <= threshold <= 1.0
    ):
        raise ValueError("threshold must be a finite number between zero and one.")

    predicted = scores >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predicted,
        average="binary",
        zero_division=0,
    )
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "row_count": int(labels.size),
        "fraud_rate": float(labels.mean()),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
    }


def claim_holdout_evaluation(report_path: Path, threshold: float) -> Path:
    """Atomically claim the one allowed holdout evaluation for a model."""

    if report_path.exists():
        raise FileExistsError(f"Holdout already evaluated: {report_path}")
    marker_path = report_path.with_name("holdout_evaluation.started")
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    with marker_path.open("x", encoding="utf-8") as marker:
        json.dump(
            {
                "threshold": float(threshold),
                "started_at": datetime.now(timezone.utc).isoformat(),
            },
            marker,
            indent=2,
        )
        marker.write("\n")
    return marker_path


def _validate_model_artifacts(model_directory: Path) -> tuple[lgb.Booster, dict[str, Any]]:
    schema_path = model_directory / "feature_schema.json"
    vocabulary_path = model_directory / "category_vocabularies.json"
    model_path = model_directory / "model" / "lightgbm_model.txt"
    for path in (schema_path, vocabulary_path, model_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required inference artifact is missing: {path}")

    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        vocabularies = json.loads(vocabulary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Model inference metadata is unreadable.") from exc
    if not isinstance(schema, dict) or not isinstance(vocabularies, dict):
        raise ValueError("Model inference metadata must contain JSON objects.")

    contract = IEEE_CIS_FEATURE_CONTRACT
    expected_indices = list(
        range(contract.numeric_feature_count, contract.feature_count)
    )
    if (
        schema.get("numeric_features") != list(contract.numeric_features)
        or schema.get("categorical_features") != list(contract.categorical_features)
        or schema.get("categorical_feature_indices") != expected_indices
        or schema.get("total_feature_count") != contract.feature_count
    ):
        raise ValueError("Model feature schema does not match the service contract.")
    if set(vocabularies) != set(contract.categorical_features):
        raise ValueError("Model vocabulary names do not match the service contract.")

    booster = lgb.Booster(model_file=str(model_path))
    if booster.num_feature() != contract.feature_count:
        raise ValueError("Model feature count does not match the service contract.")
    return booster, vocabularies


def evaluate_holdout(
    paths: ServicePaths,
    *,
    threshold: float,
    model_id: str | None = None,
) -> dict[str, int | float | str]:
    """Score and persist one holdout report for the selected model."""

    model_directory = resolve_model_directory(
        paths.models / "lightgbm_baseline_temporal_70_10_20",
        model_id,
    )
    manifest_path = model_directory / "execution_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Training execution manifest is unreadable.") from exc
    if not isinstance(manifest, dict):
        raise ValueError("Training execution manifest must be a JSON object.")
    if manifest.get("status") != "completed":
        raise ValueError("Holdout evaluation requires a completed training run.")
    etl_id = manifest.get("source_etl_execution_id")
    if not isinstance(etl_id, str) or not etl_id:
        raise ValueError("Training manifest is missing its ETL lineage.")

    artifacts = _load_feature_artifacts(
        paths.features / etl_id / SPLIT_VERSION,
        etl_id,
    )
    booster, trained_vocabularies = _validate_model_artifacts(model_directory)
    try:
        current_vocabularies = json.loads(
            artifacts.category_vocabulary_path.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Feature category vocabularies are unreadable.") from exc
    if not isinstance(current_vocabularies, dict):
        raise ValueError("Feature category vocabularies must be a JSON object.")
    if trained_vocabularies != current_vocabularies:
        raise ValueError(
            "Feature vocabularies differ from training. Rebuild features and retrain."
        )

    report_path = model_directory / "metrics" / "holdout_metrics.json"
    claim_holdout_evaluation(report_path, threshold)
    matrix_path = model_directory / "matrices" / "holdout_evaluation.npy"
    try:
        matrix_artifact = ModelMatrixBuilder().build(
            artifacts.holdout,
            matrix_path.resolve(),
        )
        if matrix_artifact.feature_count != booster.num_feature():
            raise ValueError("Holdout matrix feature count does not match the model.")
        features = np.load(matrix_artifact.matrix_path, mmap_mode="r", allow_pickle=False)
        scores = np.asarray(booster.predict(features, num_threads=1), dtype=np.float64)
        del features
        labels = np.load(artifacts.holdout.labels_path, allow_pickle=False)
        if labels.shape[0] != scores.shape[0]:
            raise ValueError("Holdout labels and model scores have different row counts.")
        metrics = holdout_metrics(labels, scores, threshold)
        report: dict[str, int | float | str] = {
            **metrics,
            "model_execution_id": model_directory.name,
            "source_etl_execution_id": etl_id,
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
        }
        with report_path.open("x", encoding="utf-8") as output:
            json.dump(report, output, indent=2, sort_keys=True, allow_nan=False)
            output.write("\n")
        return report
    finally:
        matrix_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--threshold",
        type=float,
        required=True,
        help="Choose once from validation results before running holdout evaluation.",
    )
    parser.add_argument("--model-id", help="Model UUID; defaults to the latest completed model.")
    args = parser.parse_args()
    if not math.isfinite(args.threshold) or not 0.0 <= args.threshold <= 1.0:
        parser.error("threshold must be a finite value between 0 and 1")

    try:
        report = evaluate_holdout(
            ServicePaths(default_service_root()),
            threshold=args.threshold,
            model_id=args.model_id,
        )
    except (FileNotFoundError, FileExistsError, OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
