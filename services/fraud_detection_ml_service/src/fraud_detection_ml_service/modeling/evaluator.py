
from __future__ import annotations

import logging
import os
import uuid

from dataclasses import asdict, dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from fraud_detection_ml_service.modeling.matrix_builder import (
    ModelMatrixArtifact,
)
from fraud_detection_ml_service.modeling.models import (
    ModelEvaluationMetrics,
)
from fraud_detection_ml_service.modeling.threshold_analyzer import (
    ThresholdAnalyzer,
)
from fraud_detection_ml_service.modeling.training_execution import (
    TrainingExecutionManager,
)


class ModelEvaluationError(RuntimeError):
    """Raised when model evaluation fails."""


@dataclass(frozen=True, slots=True)
class ModelEvaluationResult:
    """Persisted validation evaluation output."""

    metrics: ModelEvaluationMetrics
    predictions_path: Path
    metrics_path: Path
    threshold_report_path: Path
    threshold_curve_path: Path


class ModelEvaluator:
    """Evaluate binary classification models on held-out validation data."""

    def __init__(
        self,
        threshold: float,
        execution: TrainingExecutionManager,
    ) -> None:
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not np.isfinite(threshold)
            or not 0.0 <= threshold <= 1.0
        ):
            raise ValueError(
                "threshold must be finite and in [0, 1]."
            )

        if not isinstance(execution, TrainingExecutionManager):
            raise TypeError(
                "execution must be a TrainingExecutionManager."
            )

        self.threshold = float(threshold)
        self.execution = execution
        self.threshold_analyzer = ThresholdAnalyzer()

    def evaluate(
        self,
        model_path: Path,
        validation_matrix: ModelMatrixArtifact,
        validation_labels_path: Path,
    ) -> ModelEvaluationResult:

        if (
            not isinstance(model_path, Path)
            or not model_path.is_absolute()
        ):
            raise ValueError(
                "model_path must be an absolute Path."
            )

        if not model_path.is_file():
            raise FileNotFoundError(model_path)

        if not isinstance(validation_matrix, ModelMatrixArtifact):
            raise TypeError(
                "Invalid validation matrix artifact."
            )

        if (
            not isinstance(validation_labels_path, Path)
            or not validation_labels_path.is_absolute()
        ):
            raise ValueError(
                "validation_labels_path must be an absolute Path."
            )

        if not validation_labels_path.is_file():
            raise FileNotFoundError(validation_labels_path)

        self.execution.log(
            logging.INFO,
            "Starting validation evaluation.",
        )

        labels = np.load(
            validation_labels_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        matrix = np.load(
            validation_matrix.matrix_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        try:
            self._validate_arrays(
                matrix,
                labels,
                validation_matrix,
            )

            booster = lgb.Booster(
                model_file=str(model_path)
            )

            if (
                booster.num_feature()
                != validation_matrix.feature_count
            ):
                raise ModelEvaluationError(
                    "Model and validation feature counts differ."
                )

            self.execution.log(
                logging.INFO,
                "Generating validation probabilities.",
            )

            probabilities = np.asarray(
                booster.predict(
                    matrix,
                    num_threads=1,
                ),
                dtype=np.float64,
            )

            if probabilities.shape != labels.shape:
                raise ModelEvaluationError(
                    "Prediction and label dimensions differ."
                )

            if (
                not np.isfinite(probabilities).all()
                or (probabilities < 0.0).any()
                or (probabilities > 1.0).any()
            ):
                raise ModelEvaluationError(
                    "Predictions contain invalid probabilities."
                )

            predictions_path = (
                self.execution.paths.metrics
                / "validation_predictions.npy"
            )

            self._persist_predictions(
                predictions_path,
                probabilities,
            )

            self.execution.log(
                logging.INFO,
                "Validation probabilities persisted: %s",
                predictions_path,
            )

            self.execution.log(
                logging.INFO,
                "Analyzing validation decision thresholds.",
            )

            threshold_result = self.threshold_analyzer.analyze(
                y_true=labels,
                y_probability=probabilities,
            )

            threshold_report_path = (
                self.execution.paths.metrics
                / "threshold_analysis.json"
            )

            threshold_curve_path = (
                self.execution.paths.metrics
                / "threshold_curve.csv"
            )

            self.execution.write_json(
                Path("metrics/threshold_analysis.json"),
                asdict(threshold_result.report),
            )

            self.threshold_analyzer.persist_curve(
                threshold_curve_path,
                threshold_result.curve,
            )

            maximum_f1 = threshold_result.report.maximum_f1

            self.execution.log(
                logging.INFO,
                (
                    "Maximum-F1 operating point | "
                    "Threshold=%.6f | Precision=%.6f | "
                    "Recall=%.6f | F1=%.6f | "
                    "FPR=%.6f | FP/1000 negatives=%.3f"
                ),
                maximum_f1.threshold,
                maximum_f1.precision,
                maximum_f1.recall,
                maximum_f1.f1_score,
                maximum_f1.false_positive_rate,
                maximum_f1.false_positives_per_1000_negatives,
            )

            for target, point in (
                threshold_result.report.precision_constrained.items()
            ):
                if point is None:
                    self.execution.log(
                        logging.WARNING,
                        "Precision target %s is not achievable.",
                        target,
                    )
                    continue

                self.execution.log(
                    logging.INFO,
                    (
                        "Precision-constrained operating point | "
                        "Target=%s | Threshold=%.6f | "
                        "Precision=%.6f | Recall=%.6f | "
                        "FPR=%.6f | FP/1000 negatives=%.3f"
                    ),
                    target,
                    point.threshold,
                    point.precision,
                    point.recall,
                    point.false_positive_rate,
                    point.false_positives_per_1000_negatives,
                )

            for target, point in (
                threshold_result.report.recall_constrained.items()
            ):
                if point is None:
                    self.execution.log(
                        logging.WARNING,
                        "Recall target %s is not achievable.",
                        target,
                    )
                    continue

                self.execution.log(
                    logging.INFO,
                    (
                        "Recall-constrained operating point | "
                        "Target=%s | Threshold=%.6f | "
                        "Precision=%.6f | Recall=%.6f | "
                        "FPR=%.6f | FP/1000 negatives=%.3f"
                    ),
                    target,
                    point.threshold,
                    point.precision,
                    point.recall,
                    point.false_positive_rate,
                    point.false_positives_per_1000_negatives,
                )

            binary_predictions = (
                probabilities >= self.threshold
            ).astype(np.uint8)

            tn, fp, fn, tp = confusion_matrix(
                labels,
                binary_predictions,
                labels=[0, 1],
            ).ravel()

            metrics = ModelEvaluationMetrics(
                row_count=int(labels.size),
                fraud_count=int(np.sum(labels)),
                roc_auc=float(
                    roc_auc_score(labels, probabilities)
                ),
                average_precision=float(
                    average_precision_score(
                        labels,
                        probabilities,
                    )
                ),
                precision=float(
                    precision_score(
                        labels,
                        binary_predictions,
                        zero_division=0,
                    )
                ),
                recall=float(
                    recall_score(
                        labels,
                        binary_predictions,
                        zero_division=0,
                    )
                ),
                f1_score=float(
                    f1_score(
                        labels,
                        binary_predictions,
                        zero_division=0,
                    )
                ),
                true_positives=int(tp),
                true_negatives=int(tn),
                false_positives=int(fp),
                false_negatives=int(fn),
                threshold=self.threshold,
            )

            metrics_path = (
                self.execution.paths.metrics
                / "validation_metrics.json"
            )

            self.execution.write_json(
                Path("metrics/validation_metrics.json"),
                asdict(metrics),
            )

            self.execution.log(
                logging.INFO,
                (
                    "Validation metrics | ROC-AUC=%.6f | AP=%.6f | "
                    "Precision=%.6f | Recall=%.6f | F1=%.6f"
                ),
                metrics.roc_auc,
                metrics.average_precision,
                metrics.precision,
                metrics.recall,
                metrics.f1_score,
            )

            self.execution.log(
                logging.INFO,
                (
                    "Confusion matrix | TN=%d | FP=%d | "
                    "FN=%d | TP=%d"
                ),
                metrics.true_negatives,
                metrics.false_positives,
                metrics.false_negatives,
                metrics.true_positives,
            )

            return ModelEvaluationResult(
                metrics=metrics,
                predictions_path=predictions_path,
                metrics_path=metrics_path,
                threshold_report_path=threshold_report_path,
                threshold_curve_path=threshold_curve_path,
            )

        except Exception as exc:
            self.execution.log(
                logging.ERROR,
                "Validation evaluation failed: %s",
                exc,
            )

            if isinstance(exc, ModelEvaluationError):
                raise

            raise ModelEvaluationError(
                f"Validation evaluation failed: {exc}"
            ) from exc

        finally:
            del matrix
            del labels

    @staticmethod
    def _validate_arrays(
        matrix: np.ndarray,
        labels: np.ndarray,
        artifact: ModelMatrixArtifact,
    ) -> None:

        if matrix.shape != (
            artifact.row_count,
            artifact.feature_count,
        ):
            raise ModelEvaluationError(
                "Validation matrix shape mismatch."
            )

        if matrix.dtype != np.float32:
            raise ModelEvaluationError(
                "Validation matrix must be float32."
            )

        if labels.shape != (artifact.row_count,):
            raise ModelEvaluationError(
                "Validation label shape mismatch."
            )

        if labels.dtype != np.uint8:
            raise ModelEvaluationError(
                "Validation labels must be uint8."
            )

        if not np.isin(labels, (0, 1)).all():
            raise ModelEvaluationError(
                "Validation labels must be binary."
            )

        if np.unique(labels).size != 2:
            raise ModelEvaluationError(
                "Validation labels must contain both classes."
            )

        # LightGBM supports NaN as native missing-value input.
# Positive and negative infinity remain invalid.

        if np.isinf(matrix).any():
            raise ModelEvaluationError(
                "Validation matrix contains positive or negative infinity."
            )

    @staticmethod
    def _persist_predictions(
        destination: Path,
        probabilities: np.ndarray,
    ) -> None:

        if destination.exists():
            raise FileExistsError(destination)

        temporary_path = destination.with_name(
            f".{destination.stem}.{uuid.uuid4().hex}.tmp"
        )

        try:
            with temporary_path.open("wb") as file:
                np.save(
                    file,
                    probabilities,
                    allow_pickle=False,
                )
                file.flush()
                os.fsync(file.fileno())

            os.replace(
                temporary_path,
                destination,
            )

        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise
