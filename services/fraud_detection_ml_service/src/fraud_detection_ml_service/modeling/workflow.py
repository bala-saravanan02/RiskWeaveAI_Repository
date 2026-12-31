
from __future__ import annotations

import logging
import json
import time

from dataclasses import asdict
from pathlib import Path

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
    ModelTrainingConfig,
    ModelTrainingReport,
)
from fraud_detection_ml_service.modeling.trainer import (
    LightGBMTrainer,
)
from fraud_detection_ml_service.modeling.training_execution import (
    TrainingExecutionManager,
)


class ModelWorkflowError(RuntimeError):
    """Raised when the end-to-end model workflow fails."""


class LightGBMBaselineWorkflow:
    """Coordinate feature preparation, training and evaluation."""

    def __init__(
        self,
        config: ModelTrainingConfig,
        artifacts: FeatureExtractionArtifacts,
    ) -> None:
        if not isinstance(config, ModelTrainingConfig):
            raise TypeError("config must be ModelTrainingConfig.")

        if not isinstance(artifacts, FeatureExtractionArtifacts):
            raise TypeError(
                "artifacts must be FeatureExtractionArtifacts."
            )

        if (
            len(artifacts.numeric_feature_names)
            != artifacts.training.numeric_feature_count
        ):
            raise ModelWorkflowError(
                "Numeric feature schema mismatch."
            )

        if (
            len(artifacts.categorical_feature_names)
            != artifacts.training.categorical_feature_count
        ):
            raise ModelWorkflowError(
                "Categorical feature schema mismatch."
            )

        partitions = (
            artifacts.training,
            artifacts.validation,
            artifacts.holdout,
        )

        expected_dimensions = (
            artifacts.training.numeric_feature_count,
            artifacts.training.categorical_feature_count,
        )

        if any(
            (
                partition.numeric_feature_count,
                partition.categorical_feature_count,
            ) != expected_dimensions
            for partition in partitions
        ):
            raise ModelWorkflowError(
                "Training, validation and holdout feature dimensions differ."
            )

        if (
            artifacts.numeric_feature_names
            != IEEE_CIS_FEATURE_CONTRACT.numeric_features
            or artifacts.categorical_feature_names
            != IEEE_CIS_FEATURE_CONTRACT.categorical_features
        ):
            raise ModelWorkflowError(
                "Feature artifacts do not match the canonical feature contract."
            )

        self.config = config
        self.artifacts = artifacts

    def run(self) -> ModelTrainingReport:
        execution = TrainingExecutionManager(
            output_root=self.config.output_directory,
            configuration=asdict(self.config),
            source_etl_execution_id=(
                self.artifacts.source_etl_execution_id
            ),
        )

        initialized = False
        started_at = time.perf_counter()

        try:
            execution.initialize()
            initialized = True

            execution.log(
                logging.INFO,
                "Starting LightGBM baseline workflow.",
            )

            configuration_path = execution.write_json(
                Path("configuration.json"),
                asdict(self.config),
            )

            execution.update_manifest(
                status="preparing_data",
                stage="matrix_preparation",
                details={
                    "training_rows": self.artifacts.training.row_count,
                    "validation_rows": self.artifacts.validation.row_count,
                    "numeric_features": len(
                        self.artifacts.numeric_feature_names
                    ),
                    "categorical_features": len(
                        self.artifacts.categorical_feature_names
                    ),
                    "holdout_rows": self.artifacts.holdout.row_count,
                    "split_version": self.artifacts.split_version,
                    "training_cutoff_transaction_dt": (
                        self.artifacts.training_cutoff_transaction_dt
                    ),
                    "validation_cutoff_transaction_dt": (
                        self.artifacts.validation_cutoff_transaction_dt
                    ),
                },
            )

            execution.log(
                logging.INFO,
                "Building training and validation matrices.",
            )

            matrix_builder = ModelMatrixBuilder(
                batch_size=2048,
            )

            training_matrix = matrix_builder.build(
                partition=self.artifacts.training,
                output_path=(
                    execution.paths.matrices / "training_matrix.npy"
                ),
            )

            validation_matrix = matrix_builder.build(
                partition=self.artifacts.validation,
                output_path=(
                    execution.paths.matrices / "validation_matrix.npy"
                ),
            )

            execution.log(
                logging.INFO,
                "Both model matrices constructed successfully.",
            )

            feature_names = (
                self.artifacts.numeric_feature_names
                + self.artifacts.categorical_feature_names
            )

            trainer = LightGBMTrainer(
                config=self.config,
                execution=execution,
            )

            training_result = trainer.train(
                training_matrix=training_matrix,
                validation_matrix=validation_matrix,
                training_labels_path=(
                    self.artifacts.training.labels_path
                ),
                validation_labels_path=(
                    self.artifacts.validation.labels_path
                ),
                feature_names=feature_names,
            )

            execution.update_manifest(
                status="evaluating",
                stage="evaluation",
                details={
                    "best_iteration": training_result.best_iteration,
                    "checkpoint_count": (
                        training_result.checkpoint_count
                    ),
                },
            )

            evaluator = ModelEvaluator(
                threshold=self.config.evaluation_threshold,
                execution=execution,
            )

            evaluation_result = evaluator.evaluate(
                model_path=training_result.best_model_path,
                validation_matrix=validation_matrix,
                validation_labels_path=(
                    self.artifacts.validation.labels_path
                ),
            )

            report = ModelTrainingReport(
                execution_id=execution.execution_id,
                source_etl_execution_id=(
                    self.artifacts.source_etl_execution_id
                ),
                training_row_count=self.artifacts.training.row_count,
                validation_row_count=self.artifacts.validation.row_count,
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
                Path("feature_schema.json"),
                {
                    "numeric_features": list(
                        self.artifacts.numeric_feature_names
                    ),
                    "categorical_features": list(
                        self.artifacts.categorical_feature_names
                    ),
                    "categorical_feature_indices": list(
                        training_matrix.categorical_feature_indices
                    ),
                    "total_feature_count": len(feature_names),
                },
            )

            try:
                vocabulary_payload = json.loads(
                    self.artifacts.category_vocabulary_path.read_text(
                        encoding="utf-8"
                    )
                )
            except (OSError, json.JSONDecodeError) as exc:
                raise ModelWorkflowError(
                    "Unable to read training category vocabularies."
                ) from exc

            if not isinstance(vocabulary_payload, dict):
                raise ModelWorkflowError(
                    "Training category vocabularies must be a JSON object."
                )

            execution.write_json(
                Path("category_vocabularies.json"),
                vocabulary_payload,
            )

            execution.write_json(
                Path("inference_metadata.json"),
                {
                    "source_etl_execution_id": (
                        self.artifacts.source_etl_execution_id
                    ),
                    "category_vocabulary_path": str(
                        self.artifacts.category_vocabulary_path
                    ),
                },
            )

            execution.write_json(
                Path("metrics/training_report.json"),
                asdict(report),
            )

            execution.update_manifest(
                status="completed",
                stage="completion",
                details={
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
                    "roc_auc": (
                        report.validation_metrics.roc_auc
                    ),
                    "average_precision": (
                        report.validation_metrics.average_precision
                    ),
                },
            )

            execution.log(
                logging.INFO,
                "LightGBM baseline workflow completed successfully.",
            )

            return report

        except BaseException as exc:
            if initialized:
                try:
                    execution.record_failure(exc)
                except Exception:
                    execution.log(
                        logging.ERROR,
                        "Unable to persist failure manifest: %s",
                        exc,
                    )

            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise

            raise ModelWorkflowError(
                f"LightGBM baseline workflow failed: {exc}"
            ) from exc

        finally:
            if initialized:
                execution.close()
