
from __future__ import annotations

from fraud_detection_ml_service.runs import required_execution_id

import hashlib
import json
import logging

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from fraud_detection_ml_service.modeling.evaluator import (
    ModelEvaluator,
)
from fraud_detection_ml_service.modeling.feature_contract import (
    IEEE_CIS_FEATURE_CONTRACT,
)
from fraud_detection_ml_service.modeling.matrix_builder import (
    ModelMatrixBuilder,
)
from fraud_detection_ml_service.modeling.models import (
    FeatureExtractionArtifacts,
    FeaturePartitionArtifacts,
)
from fraud_detection_ml_service.modeling.training_execution import (
    TrainingExecutionManager,
)


ETL_EXECUTION_ID = (
    required_execution_id("FRAUD_ETL_EXECUTION_ID")
)

TRAINING_EXECUTION_ID = (
    required_execution_id("FRAUD_TRAINING_EXECUTION_ID")
)

TRAINING_CUTOFF = 10_437_996
VALIDATION_CUTOFF = 12_192_842

TRAINING_ROWS = 413_378
VALIDATION_ROWS = 59_054
HOLDOUT_ROWS = 118_108

NUMERIC_FEATURE_COUNT = 382
CATEGORICAL_FEATURE_COUNT = 49

EVALUATION_THRESHOLD = 0.5
MATRIX_BATCH_SIZE = 2048


def validation_population_fingerprint(path: Path) -> str:
    """Hash the canonical, order-independent validation transaction IDs."""

    if not path.is_file():
        raise FileNotFoundError(path)

    transaction_ids = np.load(
        path,
        mmap_mode="r",
        allow_pickle=False,
    )

    if transaction_ids.ndim != 1 or transaction_ids.dtype != np.int64:
        raise ValueError(
            "Validation transaction IDs must be a one-dimensional int64 array."
        )

    if transaction_ids.size == 0:
        raise ValueError("Validation transaction IDs cannot be empty.")

    sorted_ids = np.sort(transaction_ids)

    if np.any(sorted_ids[1:] == sorted_ids[:-1]):
        raise ValueError("Validation transaction IDs contain duplicates.")

    canonical_bytes = sorted_ids.astype(
        "<i8",
        copy=False,
    ).tobytes()

    return hashlib.sha256(canonical_bytes).hexdigest()


def build_artifacts(
    project_root: Path,
) -> FeatureExtractionArtifacts:
    """Build descriptors for the canonical three-way feature extraction."""

    feature_root = (
        project_root
        / "data"
        / "processed"
        / "ieee_cis"
        / "model_features"
        / ETL_EXECUTION_ID
        / "temporal_70_10_20"
    )

    def build_partition(
        name: str,
        row_count: int,
    ) -> FeaturePartitionArtifacts:
        return FeaturePartitionArtifacts(
            numeric_features_path=(
                feature_root / f"{name}_numeric.npy"
            ),
            categorical_features_path=(
                feature_root / f"{name}_categorical.npy"
            ),
            labels_path=(
                feature_root / f"{name}_labels.npy"
            ),
            transaction_ids_path=(
                feature_root / f"{name}_transaction_ids.npy"
            ),
            row_count=row_count,
            numeric_feature_count=NUMERIC_FEATURE_COUNT,
            categorical_feature_count=CATEGORICAL_FEATURE_COUNT,
        )

    return FeatureExtractionArtifacts(
        training=build_partition(
            "training",
            TRAINING_ROWS,
        ),
        validation=build_partition(
            "validation",
            VALIDATION_ROWS,
        ),
        holdout=build_partition(
            "holdout",
            HOLDOUT_ROWS,
        ),
        category_vocabulary_path=(
            feature_root / "category_vocabularies.json"
        ),
        numeric_feature_names=(
            IEEE_CIS_FEATURE_CONTRACT.numeric_features
        ),
        categorical_feature_names=(
            IEEE_CIS_FEATURE_CONTRACT.categorical_features
        ),
        source_etl_execution_id=ETL_EXECUTION_ID,
        training_cutoff_transaction_dt=TRAINING_CUTOFF,
        validation_cutoff_transaction_dt=VALIDATION_CUTOFF,
        split_version="temporal_70_10_20",
    )


def validate_artifacts(
    artifacts: FeatureExtractionArtifacts,
) -> None:
    """Validate evaluation inputs without loading the holdout."""

    validation = artifacts.validation

    required_paths = [
        artifacts.category_vocabulary_path,
        validation.numeric_features_path,
        validation.categorical_features_path,
        validation.labels_path,
        validation.transaction_ids_path,
    ]

    missing = [
        path for path in required_paths
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing evaluation artifacts:\n"
            + "\n".join(str(path) for path in missing)
        )

    if validation.row_count != VALIDATION_ROWS:
        raise ValueError("Unexpected validation row count.")

    if artifacts.training.row_count != TRAINING_ROWS:
        raise ValueError("Unexpected training row count.")

    if artifacts.holdout.row_count != HOLDOUT_ROWS:
        raise ValueError("Unexpected holdout row count.")

    if (
        artifacts.training_cutoff_transaction_dt
        != TRAINING_CUTOFF
    ):
        raise ValueError("Training cutoff mismatch.")

    if (
        artifacts.validation_cutoff_transaction_dt
        != VALIDATION_CUTOFF
    ):
        raise ValueError("Validation cutoff mismatch.")

    if artifacts.split_version != "temporal_70_10_20":
        raise ValueError("Unexpected split version.")

    if (
        len(artifacts.numeric_feature_names)
        != NUMERIC_FEATURE_COUNT
    ):
        raise ValueError("Unexpected numeric feature count.")

    if (
        len(artifacts.categorical_feature_names)
        != CATEGORICAL_FEATURE_COUNT
    ):
        raise ValueError("Unexpected categorical feature count.")

    if (
        artifacts.source_etl_execution_id
        != ETL_EXECUTION_ID
    ):
        raise ValueError("Source ETL execution mismatch.")

    print("FEATURE ARTIFACT VALIDATION: PASS")
    print(f"Training rows: {TRAINING_ROWS:,}")
    print(f"Validation rows: {VALIDATION_ROWS:,}")
    print(f"Holdout rows: {HOLDOUT_ROWS:,}")
    print(
        "Feature count: "
        f"{NUMERIC_FEATURE_COUNT + CATEGORICAL_FEATURE_COUNT}"
    )
    print("Holdout evaluation: DISABLED")


def validate_training_execution(
    training_root: Path,
    model_path: Path,
) -> dict[str, Any]:
    """Verify that the selected completed training execution exists."""

    manifest_path = (
        training_root / "execution_manifest.json"
    )

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Training manifest not found: {manifest_path}"
        )

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}"
        )

    with manifest_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        manifest = json.load(file)

    if manifest.get("execution_id") != TRAINING_EXECUTION_ID:
        raise ValueError("Training execution ID mismatch.")

    if manifest.get("source_etl_execution_id") != ETL_EXECUTION_ID:
        raise ValueError("Training source ETL execution mismatch.")

    if manifest.get("status") != "completed":
        raise ValueError(
            "Training execution is not completed."
        )

    print("TRAINING EXECUTION VALIDATION: PASS")
    print(f"Training execution: {TRAINING_EXECUTION_ID}")
    print(f"Model: {model_path}")

    return manifest


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    project_root = Path(__file__).resolve().parents[4]

    artifacts = build_artifacts(project_root)

    validate_artifacts(artifacts)

    model_output_root = (
        project_root
        / "data"
        / "models"
        / "ieee_cis"
        / "lightgbm_baseline_temporal_70_10_20"
    )

    training_root = (
        model_output_root / TRAINING_EXECUTION_ID
    )

    model_path = (
        training_root
        / "model"
        / "lightgbm_model.txt"
    )

    validate_training_execution(
        training_root=training_root,
        model_path=model_path,
    )

    validation_fingerprint = validation_population_fingerprint(
        artifacts.validation.transaction_ids_path
    )

    evaluation_output_root = (
        project_root
        / "data"
        / "models"
        / "ieee_cis"
        / "lightgbm_baseline_temporal_70_10_20_evaluations"
    )

    configuration = {
        "evaluation_type": "chronological_validation",
        "split_version": "temporal_70_10_20",
        "training_execution_id": TRAINING_EXECUTION_ID,
        "source_etl_execution_id": ETL_EXECUTION_ID,
        "training_cutoff_transaction_dt": TRAINING_CUTOFF,
        "validation_cutoff_transaction_dt": VALIDATION_CUTOFF,
        "model_path": str(model_path),
        "training_rows": TRAINING_ROWS,
        "validation_rows": VALIDATION_ROWS,
        "holdout_rows": HOLDOUT_ROWS,
        "feature_count": (
            NUMERIC_FEATURE_COUNT
            + CATEGORICAL_FEATURE_COUNT
        ),
        "threshold": EVALUATION_THRESHOLD,
        "matrix_batch_size": MATRIX_BATCH_SIZE,
        "holdout_evaluated": False,
        "validation_transaction_ids_sha256": validation_fingerprint,
    }

    execution = TrainingExecutionManager(
        output_root=evaluation_output_root,
        configuration=configuration,
        source_etl_execution_id=ETL_EXECUTION_ID,
    )

    initialized = False

    try:
        execution.initialize()
        initialized = True

        print("\n========== VALIDATION EVALUATION ==========")
        print(f"Evaluation execution: {execution.execution_id}")
        print(f"Training execution: {TRAINING_EXECUTION_ID}")
        print(f"Model: {model_path}")
        print(f"Threshold: {EVALUATION_THRESHOLD}")

        execution.update_manifest(
            status="preparing_data",
            stage="matrix_preparation",
            details={
                "message": "Building validation feature matrix.",
                "validation_rows": VALIDATION_ROWS,
                "holdout_evaluated": False,
            },
        )

        matrix_builder = ModelMatrixBuilder(
            batch_size=MATRIX_BATCH_SIZE,
        )

        validation_matrix_path = (
            execution.paths.matrices
            / "validation_matrix.npy"
        )

        validation_matrix = matrix_builder.build(
            partition=artifacts.validation,
            output_path=validation_matrix_path,
        )

        if validation_matrix.row_count != VALIDATION_ROWS:
            raise ValueError(
                "Built validation matrix row count mismatch."
            )

        if (
            validation_matrix.feature_count
            != NUMERIC_FEATURE_COUNT + CATEGORICAL_FEATURE_COUNT
        ):
            raise ValueError(
                "Built validation matrix feature count mismatch."
            )

        execution.log(
            logging.INFO,
            (
                "Validation matrix ready | "
                "Rows=%d | Features=%d | Dtype=%s"
            ),
            validation_matrix.row_count,
            validation_matrix.feature_count,
            validation_matrix.dtype,
        )

        execution.update_manifest(
            status="evaluating",
            stage="evaluation",
            details={
                "training_execution_id": TRAINING_EXECUTION_ID,
                "matrix_path": str(
                    validation_matrix.matrix_path
                ),
                "validation_rows": validation_matrix.row_count,
                "feature_count": validation_matrix.feature_count,
                "holdout_evaluated": False,
            },
        )

        evaluator = ModelEvaluator(
            threshold=EVALUATION_THRESHOLD,
            execution=execution,
        )

        result = evaluator.evaluate(
            model_path=model_path,
            validation_matrix=validation_matrix,
            validation_labels_path=(
                artifacts.validation.labels_path
            ),
        )

        execution.update_manifest(
            status="completed",
            stage="completion",
            details={
                "training_execution_id": TRAINING_EXECUTION_ID,
                "metrics_path": str(result.metrics_path),
                "predictions_path": str(result.predictions_path),
                "threshold_report_path": str(
                    result.threshold_report_path
                ),
                "threshold_curve_path": str(
                    result.threshold_curve_path
                ),
                "roc_auc": result.metrics.roc_auc,
                "average_precision": (
                    result.metrics.average_precision
                ),
                "precision": result.metrics.precision,
                "recall": result.metrics.recall,
                "f1_score": result.metrics.f1_score,
                "holdout_evaluated": False,
            },
        )

        print("\n========== EVALUATION COMPLETED ==========")

        print(
            json.dumps(
                asdict(result),
                indent=2,
                default=str,
            )
        )

        print("\n========== EXECUTION ARTIFACTS ==========")
        print(f"Execution root: {execution.paths.root}")
        print(f"Metrics: {result.metrics_path}")
        print(f"Predictions: {result.predictions_path}")
        print(f"Threshold report: {result.threshold_report_path}")
        print(f"Threshold curve: {result.threshold_curve_path}")

    except Exception as exc:
        if initialized:
            try:
                execution.record_failure(exc)
            except Exception:
                logging.exception(
                    "Could not persist evaluation failure."
                )

        raise

    finally:
        if initialized:
            execution.close()


if __name__ == "__main__":
    main()
