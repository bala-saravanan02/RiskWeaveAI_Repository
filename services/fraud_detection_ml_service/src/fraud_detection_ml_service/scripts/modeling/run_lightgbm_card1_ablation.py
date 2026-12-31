from __future__ import annotations

from fraud_detection_ml_service.runs import required_execution_id

from fraud_detection_ml_service.runs import required_execution_id

import json
import logging
import time

from dataclasses import asdict
from pathlib import Path

import numpy as np

from fraud_detection_ml_service.modeling.evaluator import (
    ModelEvaluator,
)
from fraud_detection_ml_service.modeling.feature_contract import (
    IEEE_CIS_FEATURE_CONTRACT,
)
from fraud_detection_ml_service.modeling.matrix_builder import (
    ModelMatrixArtifact,
)
from fraud_detection_ml_service.modeling.models import (
    ModelTrainingConfig,
    ModelTrainingReport,
)
from fraud_detection_ml_service.modeling.trainer import (
    LightGBMTrainer,
)
from fraud_detection_ml_service.modeling.training_execution import (
    TrainingExecutionManager,
)


ETL_EXECUTION_ID = (
    required_execution_id("FRAUD_ETL_EXECUTION_ID")
)

MATRIX_EXECUTION_ID = (
    required_execution_id("FRAUD_MATRIX_EXECUTION_ID")
)

BASELINE_FEATURE_COUNT = 431
ABLATION_FEATURE_COUNT = 430
NUMERIC_FEATURE_COUNT = 382

CARD1_NAME = "card1"
CARD1_CATEGORICAL_INDEX = 1


def validate_inputs(
    project_root: Path,
) -> tuple[Path, Path, Path]:
    """Resolve and validate all immutable experiment inputs."""

    feature_root = (
        project_root
        / "data"
        / "processed"
        / "ieee_cis"
        / "model_features"
        / ETL_EXECUTION_ID
    ).resolve()

    matrix_root = (
        project_root
        / "data"
        / "models"
        / "ieee_cis"
        / "lightgbm_card1_ablation"
        / MATRIX_EXECUTION_ID
        / "matrices"
    ).resolve()

    training_matrix_path = (
        matrix_root / "training_matrix.npy"
    )

    validation_matrix_path = (
        matrix_root / "validation_matrix.npy"
    )

    training_labels_path = (
        feature_root / "training_labels.npy"
    )

    validation_labels_path = (
        feature_root / "validation_labels.npy"
    )

    required_paths = (
        training_matrix_path,
        validation_matrix_path,
        training_labels_path,
        validation_labels_path,
    )

    missing = [
        path for path in required_paths
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing ablation input artifacts:\n"
            + "\n".join(str(path) for path in missing)
        )

    return (
        training_matrix_path,
        validation_matrix_path,
        feature_root,
    )


def build_feature_schema() -> tuple[
    tuple[str, ...],
    tuple[str, ...],
]:
    """Build the canonical feature order with card1 excluded."""

    numeric_names = (
        IEEE_CIS_FEATURE_CONTRACT.numeric_features
    )

    original_categorical_names = (
        IEEE_CIS_FEATURE_CONTRACT.categorical_features
    )

    if (
        original_categorical_names[CARD1_CATEGORICAL_INDEX]
        != CARD1_NAME
    ):
        raise ValueError(
            "Canonical categorical feature order changed: "
            "card1 is no longer at index 1."
        )

    categorical_names = tuple(
        name
        for name in original_categorical_names
        if name != CARD1_NAME
    )

    if len(numeric_names) != NUMERIC_FEATURE_COUNT:
        raise ValueError("Unexpected numeric feature count.")

    if len(original_categorical_names) != 49:
        raise ValueError("Unexpected baseline categorical count.")

    if len(categorical_names) != 48:
        raise ValueError("Unexpected ablation categorical count.")

    feature_names = numeric_names + categorical_names

    if len(feature_names) != ABLATION_FEATURE_COUNT:
        raise ValueError("Unexpected ablation feature count.")

    if CARD1_NAME in feature_names:
        raise ValueError("card1 remains in the ablation feature schema.")

    return numeric_names, categorical_names


def build_matrix_artifacts(
    training_matrix_path: Path,
    validation_matrix_path: Path,
) -> tuple[ModelMatrixArtifact, ModelMatrixArtifact]:

    categorical_indices = tuple(
        range(
            NUMERIC_FEATURE_COUNT,
            ABLATION_FEATURE_COUNT,
        )
    )

    training_matrix = ModelMatrixArtifact(
        matrix_path=training_matrix_path,
        row_count=472_432,
        feature_count=ABLATION_FEATURE_COUNT,
        categorical_feature_indices=categorical_indices,
        dtype=np.dtype(np.float32),
    )

    validation_matrix = ModelMatrixArtifact(
        matrix_path=validation_matrix_path,
        row_count=118_108,
        feature_count=ABLATION_FEATURE_COUNT,
        categorical_feature_indices=categorical_indices,
        dtype=np.dtype(np.float32),
    )

    return training_matrix, validation_matrix


def validate_matrix_files(
    training_matrix: ModelMatrixArtifact,
    validation_matrix: ModelMatrixArtifact,
) -> None:
    """Validate matrix headers without loading the complete matrices."""

    for name, artifact in (
        ("training", training_matrix),
        ("validation", validation_matrix),
    ):
        matrix = np.load(
            artifact.matrix_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        expected_shape = (
            artifact.row_count,
            ABLATION_FEATURE_COUNT,
        )

        if matrix.shape != expected_shape:
            raise ValueError(
                f"{name} matrix shape mismatch: "
                f"{matrix.shape} != {expected_shape}"
            )

        if matrix.dtype != np.float32:
            raise ValueError(
                f"{name} matrix must use float32."
            )

        del matrix

    if (
        training_matrix.categorical_feature_indices
        != validation_matrix.categorical_feature_indices
    ):
        raise ValueError(
            "Training and validation categorical indices differ."
        )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    logger = logging.getLogger(__name__)

    project_root = Path(__file__).resolve().parents[4]

    (
        training_matrix_path,
        validation_matrix_path,
        feature_root,
    ) = validate_inputs(project_root)

    numeric_names, categorical_names = build_feature_schema()

    feature_names = numeric_names + categorical_names

    training_matrix, validation_matrix = build_matrix_artifacts(
        training_matrix_path,
        validation_matrix_path,
    )

    validate_matrix_files(
        training_matrix,
        validation_matrix,
    )

    training_labels_path = (
        feature_root / "training_labels.npy"
    )

    validation_labels_path = (
        feature_root / "validation_labels.npy"
    )

    config = ModelTrainingConfig(
        output_directory=(
            project_root
            / "data"
            / "models"
            / "ieee_cis"
            / "lightgbm_card1_ablation"
        ).resolve(),
        num_boost_round=2000,
        early_stopping_rounds=100,
        log_period=25,
        checkpoint_interval=100,
        num_threads=1,
        random_seed=42,
        num_leaves=31,
        learning_rate=0.05,
        max_bin=127,
        min_data_in_leaf=100,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l1=0.0,
        lambda_l2=5.0,
        evaluation_threshold=0.5,
        overwrite=False,
    )

    execution = TrainingExecutionManager(
        output_root=config.output_directory,
        configuration=asdict(config),
        source_etl_execution_id=ETL_EXECUTION_ID,
    )

    initialized = False
    started_at = time.perf_counter()

    try:
        execution.initialize()
        initialized = True

        execution.log(
            logging.INFO,
            "Starting controlled card1 ablation experiment.",
        )

        configuration_path = execution.write_json(
            Path("configuration.json"),
            asdict(config),
        )

        execution.write_json(
            Path("feature_schema.json"),
            {
                "experiment": "card1_ablation",
                "excluded_features": [CARD1_NAME],
                "numeric_features": list(numeric_names),
                "categorical_features": list(categorical_names),
                "categorical_feature_indices": list(
                    training_matrix.categorical_feature_indices
                ),
                "total_feature_count": len(feature_names),
                "baseline_feature_count": BASELINE_FEATURE_COUNT,
                "matrix_execution_id": MATRIX_EXECUTION_ID,
            },
        )

        execution.update_manifest(
            status="preparing_data",
            stage="matrix_preparation",
            details={
                "experiment": "card1_ablation",
                "training_rows": training_matrix.row_count,
                "validation_rows": validation_matrix.row_count,
                "baseline_features": BASELINE_FEATURE_COUNT,
                "ablation_features": ABLATION_FEATURE_COUNT,
                "excluded_feature": CARD1_NAME,
                "source_matrix_execution_id": MATRIX_EXECUTION_ID,
            },
        )

        execution.log(
            logging.INFO,
            "Validated prebuilt card1 ablation matrices.",
        )

        execution.update_manifest(
            status="training",
            stage="training",
            details={
                "feature_count": len(feature_names),
                "categorical_feature_count": len(categorical_names),
                "random_seed": config.random_seed,
            },
        )

        trainer = LightGBMTrainer(
            config=config,
            execution=execution,
        )

        training_result = trainer.train(
            training_matrix=training_matrix,
            validation_matrix=validation_matrix,
            training_labels_path=training_labels_path,
            validation_labels_path=validation_labels_path,
            feature_names=feature_names,
        )

        execution.update_manifest(
            status="evaluating",
            stage="evaluation",
            details={
                "best_iteration": training_result.best_iteration,
                "checkpoint_count": training_result.checkpoint_count,
            },
        )

        evaluator = ModelEvaluator(
            threshold=config.evaluation_threshold,
            execution=execution,
        )

        evaluation_result = evaluator.evaluate(
            model_path=training_result.best_model_path,
            validation_matrix=validation_matrix,
            validation_labels_path=validation_labels_path,
        )

        report = ModelTrainingReport(
            execution_id=execution.execution_id,
            source_etl_execution_id=ETL_EXECUTION_ID,
            training_row_count=training_matrix.row_count,
            validation_row_count=validation_matrix.row_count,
            feature_count=len(feature_names),
            best_iteration=training_result.best_iteration,
            training_duration_seconds=(
                training_result.training_duration_seconds
            ),
            validation_metrics=evaluation_result.metrics,
            model_path=training_result.best_model_path,
            metrics_path=evaluation_result.metrics_path,
            configuration_path=configuration_path,
        )

        execution.write_json(
            Path("metrics/training_report.json"),
            asdict(report),
        )

        execution.update_manifest(
            status="completed",
            stage="completion",
            details={
                "experiment": "card1_ablation",
                "best_iteration": report.best_iteration,
                "training_duration_seconds": (
                    report.training_duration_seconds
                ),
                "total_workflow_duration_seconds": (
                    time.perf_counter() - started_at
                ),
                "model_path": str(report.model_path),
                "metrics_path": str(report.metrics_path),
                "predictions_path": str(
                    evaluation_result.predictions_path
                ),
                "roc_auc": report.validation_metrics.roc_auc,
                "average_precision": (
                    report.validation_metrics.average_precision
                ),
                "feature_count": report.feature_count,
            },
        )

        execution.log(
            logging.INFO,
            "Card1 ablation experiment completed successfully.",
        )

        print("\n========== CARD1 ABLATION COMPLETED ==========")
        print(
            json.dumps(
                asdict(report),
                indent=2,
                default=str,
            )
        )

    except BaseException as exc:
        if initialized:
            try:
                execution.record_failure(exc)
            except Exception:
                logger.exception(
                    "Unable to persist ablation failure."
                )

        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise

        raise RuntimeError(
            f"Card1 ablation workflow failed: {exc}"
        ) from exc

    finally:
        if initialized:
            execution.close()


if __name__ == "__main__":
    main()
