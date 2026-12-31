
from __future__ import annotations

from fraud_detection_ml_service.runs import required_execution_id

import json
import logging

from dataclasses import asdict
from pathlib import Path
from typing import Any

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

EVALUATION_THRESHOLD = 0.5

TRAINING_ROWS = 472_432
VALIDATION_ROWS = 118_108

NUMERIC_FEATURE_COUNT = 382
CATEGORICAL_FEATURE_COUNT = 48
TOTAL_FEATURE_COUNT = 430

# Canonical categorical feature order:
# ProductCD=0, card1=1, card2=2, ...
CARD1_CATEGORICAL_INDEX = 1

MATRIX_BATCH_SIZE = 2048


def build_artifacts(
    project_root: Path,
) -> FeatureExtractionArtifacts:

    feature_root = (
        project_root
        / "data"
        / "processed"
        / "ieee_cis"
        / "model_features"
        / ETL_EXECUTION_ID
    ).resolve()

    categorical_names = (
        IEEE_CIS_FEATURE_CONTRACT.categorical_features
    )

    if (
        categorical_names[CARD1_CATEGORICAL_INDEX]
        != "card1"
    ):
        raise ValueError(
            "Feature contract categorical ordering changed. "
            "Refusing to exclude an unexpected feature."
        )

    retained_categorical_names = tuple(
        name
        for index, name in enumerate(categorical_names)
        if index != CARD1_CATEGORICAL_INDEX
    )

    if len(retained_categorical_names) != CATEGORICAL_FEATURE_COUNT:
        raise ValueError(
            "Unexpected categorical feature count after card1 exclusion."
        )

    training = FeaturePartitionArtifacts(
        numeric_features_path=(
            feature_root / "training_numeric.npy"
        ),
        categorical_features_path=(
            feature_root / "training_categorical.npy"
        ),
        labels_path=(
            feature_root / "training_labels.npy"
        ),
        transaction_ids_path=(
            feature_root / "training_transaction_ids.npy"
        ),
        row_count=TRAINING_ROWS,
        numeric_feature_count=NUMERIC_FEATURE_COUNT,
        categorical_feature_count=49,
    )

    validation = FeaturePartitionArtifacts(
        numeric_features_path=(
            feature_root / "validation_numeric.npy"
        ),
        categorical_features_path=(
            feature_root / "validation_categorical.npy"
        ),
        labels_path=(
            feature_root / "validation_labels.npy"
        ),
        transaction_ids_path=(
            feature_root / "validation_transaction_ids.npy"
        ),
        row_count=VALIDATION_ROWS,
        numeric_feature_count=NUMERIC_FEATURE_COUNT,
        categorical_feature_count=49,
    )

    return FeatureExtractionArtifacts(
        training=training,
        validation=validation,
        category_vocabulary_path=(
            feature_root / "category_vocabularies.json"
        ),
        numeric_feature_names=(
            IEEE_CIS_FEATURE_CONTRACT.numeric_features
        ),
        categorical_feature_names=categorical_names,
        source_etl_execution_id=ETL_EXECUTION_ID,
        cutoff_transaction_dt=12_192_842,
    )


def validate_artifacts(
    artifacts: FeatureExtractionArtifacts,
) -> None:

    paths = [
        artifacts.category_vocabulary_path,
        artifacts.validation.numeric_features_path,
        artifacts.validation.categorical_features_path,
        artifacts.validation.labels_path,
        artifacts.validation.transaction_ids_path,
    ]

    missing = [
        path for path in paths
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing feature artifacts:\n"
            + "\n".join(str(path) for path in missing)
        )

    if artifacts.validation.row_count != VALIDATION_ROWS:
        raise ValueError(
            "Unexpected validation row count."
        )

    if (
        len(artifacts.numeric_feature_names)
        != NUMERIC_FEATURE_COUNT
    ):
        raise ValueError(
            "Unexpected numeric feature count."
        )

    if (
        len(artifacts.categorical_feature_names)
        != 49
    ):
        raise ValueError(
            "Unexpected source categorical feature count."
        )

    if (
        artifacts.categorical_feature_names[
            CARD1_CATEGORICAL_INDEX
        ] != "card1"
    ):
        raise ValueError(
            "Card1 exclusion index does not match feature contract."
        )

    print("VALIDATION FEATURE ARTIFACTS: PASS")
    print(f"Validation rows: {VALIDATION_ROWS:,}")
    print(
        f"Retained features: {TOTAL_FEATURE_COUNT}"
    )
    print(
        "Excluded categorical feature: card1"
    )


def validate_training_execution(
    training_root: Path,
    model_path: Path,
) -> dict[str, Any]:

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

    if (
        manifest.get("execution_id")
        != TRAINING_EXECUTION_ID
    ):
        raise ValueError(
            "Training execution ID mismatch."
        )

    if (
        manifest.get("source_etl_execution_id")
        != ETL_EXECUTION_ID
    ):
        raise ValueError(
            "Training source ETL execution mismatch."
        )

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
        / "lightgbm_card1_ablation"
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

    evaluation_output_root = (
        project_root
        / "data"
        / "models"
        / "ieee_cis"
        / "lightgbm_card1_ablation_evaluations"
    )

    configuration = {
        "evaluation_type": "chronological_validation",
        "experiment": "card1_ablation",
        "training_execution_id": TRAINING_EXECUTION_ID,
        "source_etl_execution_id": ETL_EXECUTION_ID,
        "model_path": model_path,
        "validation_rows": VALIDATION_ROWS,
        "numeric_feature_count": NUMERIC_FEATURE_COUNT,
        "categorical_feature_count": CATEGORICAL_FEATURE_COUNT,
        "feature_count": TOTAL_FEATURE_COUNT,
        "excluded_features": ["card1"],
        "threshold": EVALUATION_THRESHOLD,
        "matrix_batch_size": MATRIX_BATCH_SIZE,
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

        print(
            "\n========== CARD1 ABLATION EVALUATION =========="
        )
        print(f"Execution: {execution.execution_id}")
        print(f"Training execution: {TRAINING_EXECUTION_ID}")
        print(f"Model: {model_path}")
        print(f"Threshold: {EVALUATION_THRESHOLD}")

        execution.update_manifest(
            status="preparing_data",
            stage="matrix_preparation",
            details={
                "message": (
                    "Building validation matrix without card1."
                ),
                "validation_rows": VALIDATION_ROWS,
                "excluded_features": ["card1"],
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
            excluded_categorical_indices=(
                CARD1_CATEGORICAL_INDEX,
            ),
        )

        if (
            validation_matrix.row_count
            != VALIDATION_ROWS
        ):
            raise ValueError(
                "Validation matrix row count mismatch."
            )

        if (
            validation_matrix.feature_count
            != TOTAL_FEATURE_COUNT
        ):
            raise ValueError(
                "Validation matrix feature count mismatch."
            )

        expected_categorical_indices = tuple(
            range(
                NUMERIC_FEATURE_COUNT,
                TOTAL_FEATURE_COUNT,
            )
        )

        if (
            validation_matrix.categorical_feature_indices
            != expected_categorical_indices
        ):
            raise ValueError(
                "Validation categorical feature indices mismatch."
            )

        execution.log(
            logging.INFO,
            (
                "Card1-excluded validation matrix ready | "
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
                "matrix_path": validation_matrix.matrix_path,
                "validation_rows": validation_matrix.row_count,
                "feature_count": validation_matrix.feature_count,
                "excluded_features": ["card1"],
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
                "metrics_path": result.metrics_path,
                "predictions_path": result.predictions_path,
                "threshold_report_path": result.threshold_report_path,
                "threshold_curve_path": result.threshold_curve_path,
                "roc_auc": result.metrics.roc_auc,
                "average_precision": result.metrics.average_precision,
                "precision": result.metrics.precision,
                "recall": result.metrics.recall,
                "f1_score": result.metrics.f1_score,
                "feature_count": TOTAL_FEATURE_COUNT,
                "excluded_features": ["card1"],
            },
        )

        print(
            "\n========== CARD1 ABLATION EVALUATION COMPLETED =========="
        )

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
        print(
            f"Threshold report: {result.threshold_report_path}"
        )
        print(
            f"Threshold curve: {result.threshold_curve_path}"
        )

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
