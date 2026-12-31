
from __future__ import annotations

import logging
import os
import time
import uuid

from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np

from fraud_detection_ml_service.modeling.matrix_builder import (
    ModelMatrixArtifact,
)
from fraud_detection_ml_service.modeling.models import (
    ModelTrainingConfig,
)
from fraud_detection_ml_service.modeling.training_execution import (
    TrainingExecutionManager,
)


class ModelTrainingError(RuntimeError):
    """Raised when model training fails."""


@dataclass(frozen=True, slots=True)
class ModelTrainingResult:
    """Results and persisted artifacts from one training execution."""

    best_iteration: int
    training_duration_seconds: float
    checkpoint_count: int
    best_model_path: Path
    latest_checkpoint_path: Path


class LightGBMTrainer:
    """Train a deterministic, resource-constrained LightGBM baseline."""

    def __init__(
        self,
        config: ModelTrainingConfig,
        execution: TrainingExecutionManager,
    ) -> None:
        if not isinstance(config, ModelTrainingConfig):
            raise TypeError("config must be ModelTrainingConfig.")

        if not isinstance(execution, TrainingExecutionManager):
            raise TypeError(
                "execution must be TrainingExecutionManager."
            )

        self.config = config
        self.execution = execution

    def train(
        self,
        training_matrix: ModelMatrixArtifact,
        validation_matrix: ModelMatrixArtifact,
        training_labels_path: Path,
        validation_labels_path: Path,
        feature_names: tuple[str, ...],
    ) -> ModelTrainingResult:

        started_at = time.perf_counter()

        self.execution.log(
            logging.INFO,
            "Starting LightGBM training.",
        )

        self._validate_inputs(
            training_matrix,
            validation_matrix,
            training_labels_path,
            validation_labels_path,
        )

        if not isinstance(feature_names, tuple):
            raise ModelTrainingError(
                "Feature names must be supplied as a tuple."
            )

        if len(feature_names) != training_matrix.feature_count:
            raise ModelTrainingError(
                "Feature-name count does not match training matrix width."
            )

        if len(set(feature_names)) != len(feature_names):
            raise ModelTrainingError(
                "Feature names must be unique."
            )

        if not all(
            isinstance(name, str) and name.strip()
            for name in feature_names
        ):
            raise ModelTrainingError(
                "Feature names must be non-empty strings."
            )

        categorical_indices = list(
            training_matrix.categorical_feature_indices
        )

        if any(
            index < 0 or index >= training_matrix.feature_count
            for index in categorical_indices
        ):
            raise ModelTrainingError(
                "Categorical feature index is outside matrix dimensions."
            )

        if len(set(categorical_indices)) != len(categorical_indices):
            raise ModelTrainingError(
                "Categorical feature indices must be unique."
            )

        self.execution.update_manifest(
            status="training",
            stage="dataset_initialization",
            details={
                "training_rows": training_matrix.row_count,
                "validation_rows": validation_matrix.row_count,
                "feature_count": training_matrix.feature_count,
                "categorical_feature_count": len(
                    categorical_indices
                ),
            },
        )

        training_data = np.load(
            training_matrix.matrix_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        validation_data = np.load(
            validation_matrix.matrix_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        training_labels = np.load(
            training_labels_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        validation_labels = np.load(
            validation_labels_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        training_dataset: lgb.Dataset | None = None
        validation_dataset: lgb.Dataset | None = None

        checkpoint_count = 0

        latest_checkpoint = (
            self.execution.paths.checkpoints / "latest.txt"
        )

        try:
            self.execution.log(
                logging.INFO,
                "Initializing LightGBM datasets.",
            )

            # Construct parameters BEFORE constructing Dataset handles.
            # The same parameters are supplied to lgb.train().
            parameters = self._build_parameters()

            training_dataset = lgb.Dataset(
                training_data,
                label=training_labels,
                feature_name=list(feature_names),
                categorical_feature=categorical_indices,
                free_raw_data=True,
                params=parameters,
            )

            validation_dataset = lgb.Dataset(
                validation_data,
                label=validation_labels,
                feature_name=list(feature_names),
                categorical_feature=categorical_indices,
                reference=training_dataset,
                free_raw_data=True,
            )

            training_dataset.construct()
            validation_dataset.construct()

            self.execution.log(
                logging.INFO,
                "LightGBM datasets initialized successfully.",
            )

            self.execution.update_manifest(
                status="training",
                stage="training",
                details={
                    "num_boost_round": self.config.num_boost_round,
                    "early_stopping_rounds": (
                        self.config.early_stopping_rounds
                    ),
                    "checkpoint_interval": (
                        self.config.checkpoint_interval
                    ),
                },
            )

            def progress_callback(
                environment: lgb.callback.CallbackEnv,
            ) -> None:
                current_iteration = environment.iteration + 1

                if current_iteration % self.config.log_period == 0:
                    metrics = "; ".join(
                        (
                            f"{dataset_name}/{metric_name}="
                            f"{metric_value:.6f}"
                        )
                        for (
                            dataset_name,
                            metric_name,
                            metric_value,
                            _,
                        ) in environment.evaluation_result_list
                    )

                    self.execution.log(
                        logging.INFO,
                        "Iteration %d | %s",
                        current_iteration,
                        metrics,
                    )

                if (
                    current_iteration
                    % self.config.checkpoint_interval
                    == 0
                ):
                    checkpoint_path = (
                        self.execution.paths.checkpoints
                        / (
                            f"model_iteration_"
                            f"{current_iteration:06d}.txt"
                        )
                    )

                    temporary_path = checkpoint_path.with_name(
                        f".{checkpoint_path.stem}."
                        f"{uuid.uuid4().hex}.tmp"
                    )

                    try:
                        environment.model.save_model(
                            str(temporary_path),
                            num_iteration=current_iteration,
                        )

                        os.replace(
                            temporary_path,
                            checkpoint_path,
                        )

                        self.execution.write_json(
                            Path("checkpoints/latest_checkpoint.json"),
                            {
                                "iteration": current_iteration,
                                "checkpoint_path": str(checkpoint_path),
                                "execution_id": (
                                    self.execution.execution_id
                                ),
                            },
                        )

                        nonlocal checkpoint_count
                        checkpoint_count += 1

                        self.execution.log(
                            logging.INFO,
                            "Checkpoint persisted at iteration %d.",
                            current_iteration,
                        )

                    except Exception:
                        temporary_path.unlink(missing_ok=True)
                        raise

            progress_callback.order = 20
            progress_callback.before_iteration = False

            callbacks = [
                progress_callback,
                lgb.early_stopping(
                    stopping_rounds=self.config.early_stopping_rounds,
                    first_metric_only=True,
                    verbose=True,
                ),
            ]

            self.execution.log(
                logging.INFO,
                "Training started with parameters: %s",
                parameters,
            )

            booster = lgb.train(
                params=parameters,
                train_set=training_dataset,
                num_boost_round=self.config.num_boost_round,
                valid_sets=[
                    training_dataset,
                    validation_dataset,
                ],
                valid_names=[
                    "training",
                    "validation",
                ],
                callbacks=callbacks,
            )

            best_iteration = booster.best_iteration

            if best_iteration <= 0:
                best_iteration = booster.current_iteration()

            if best_iteration <= 0:
                raise ModelTrainingError(
                    "Training completed without a valid boosting iteration."
                )

            best_model_path = (
                self.execution.paths.model / "lightgbm_model.txt"
            )

            temporary_best_path = best_model_path.with_name(
                f".{best_model_path.stem}.{uuid.uuid4().hex}.tmp"
            )

            try:
                booster.save_model(
                    str(temporary_best_path),
                    num_iteration=best_iteration,
                )

                os.replace(
                    temporary_best_path,
                    best_model_path,
                )

            except Exception:
                temporary_best_path.unlink(missing_ok=True)
                raise

            latest_existing = sorted(
                self.execution.paths.checkpoints.glob(
                    "model_iteration_*.txt"
                )
            )

            if latest_existing:
                latest_checkpoint = latest_existing[-1]
            else:
                latest_checkpoint = best_model_path

            duration = time.perf_counter() - started_at

            self.execution.log(
                logging.INFO,
                (
                    "Training completed | best_iteration=%d | "
                    "duration=%.2fs | checkpoints=%d"
                ),
                best_iteration,
                duration,
                checkpoint_count,
            )

            return ModelTrainingResult(
                best_iteration=best_iteration,
                training_duration_seconds=duration,
                checkpoint_count=checkpoint_count,
                best_model_path=best_model_path,
                latest_checkpoint_path=latest_checkpoint,
            )

        except Exception as exc:
            self.execution.log(
                logging.ERROR,
                "LightGBM training failed: %s",
                exc,
            )

            raise ModelTrainingError(
                f"LightGBM training failed: {exc}"
            ) from exc

        finally:
            del training_data
            del validation_data
            del training_labels
            del validation_labels

            del training_dataset
            del validation_dataset

    def _validate_inputs(
        self,
        training_matrix: ModelMatrixArtifact,
        validation_matrix: ModelMatrixArtifact,
        training_labels_path: Path,
        validation_labels_path: Path,
    ) -> None:

        if not isinstance(training_matrix, ModelMatrixArtifact):
            raise TypeError("Invalid training matrix artifact.")

        if not isinstance(validation_matrix, ModelMatrixArtifact):
            raise TypeError("Invalid validation matrix artifact.")

        if (
            training_matrix.feature_count
            != validation_matrix.feature_count
        ):
            raise ModelTrainingError(
                "Training and validation feature counts differ."
            )

        if (
            training_matrix.categorical_feature_indices
            != validation_matrix.categorical_feature_indices
        ):
            raise ModelTrainingError(
                "Training and validation categorical indices differ."
            )

        for path in (
            training_labels_path,
            validation_labels_path,
        ):
            if not isinstance(path, Path) or not path.is_absolute():
                raise ValueError("Label paths must be absolute.")

            if not path.is_file():
                raise FileNotFoundError(path)

        for matrix in (
            training_matrix,
            validation_matrix,
        ):
            if not matrix.matrix_path.is_file():
                raise FileNotFoundError(matrix.matrix_path)

        training_labels = np.load(
            training_labels_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        validation_labels = np.load(
            validation_labels_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        try:
            if training_labels.shape != (training_matrix.row_count,):
                raise ModelTrainingError(
                    "Training label shape mismatch."
                )

            if validation_labels.shape != (
                validation_matrix.row_count,
            ):
                raise ModelTrainingError(
                    "Validation label shape mismatch."
                )

            if training_labels.dtype != np.uint8:
                raise ModelTrainingError(
                    "Training labels must be uint8."
                )

            if validation_labels.dtype != np.uint8:
                raise ModelTrainingError(
                    "Validation labels must be uint8."
                )

            if (
                not np.isin(training_labels, [0, 1]).all()
                or not np.isin(validation_labels, [0, 1]).all()
            ):
                raise ModelTrainingError(
                    "Labels must contain only binary values."
                )

            if np.unique(training_labels).size != 2:
                raise ModelTrainingError(
                    "Training labels must contain both classes."
                )

            if np.unique(validation_labels).size != 2:
                raise ModelTrainingError(
                    "Validation labels must contain both classes."
                )

        finally:
            del training_labels
            del validation_labels

    def _build_parameters(self) -> dict[str, object]:
        return {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",

            "num_leaves": self.config.num_leaves,
            "learning_rate": self.config.learning_rate,
            "max_bin": self.config.max_bin,
            "min_data_in_leaf": self.config.min_data_in_leaf,
            "feature_pre_filter": False,

            "feature_fraction": self.config.feature_fraction,
            "bagging_fraction": self.config.bagging_fraction,
            "bagging_freq": self.config.bagging_freq,

            "lambda_l1": self.config.lambda_l1,
            "lambda_l2": self.config.lambda_l2,

            "num_threads": self.config.num_threads,
            "seed": self.config.random_seed,
            "feature_fraction_seed": self.config.random_seed,
            "bagging_seed": self.config.random_seed,
            "data_random_seed": self.config.random_seed,

            "deterministic": True,
            "force_col_wise": True,
            "verbosity": -1,
        }
