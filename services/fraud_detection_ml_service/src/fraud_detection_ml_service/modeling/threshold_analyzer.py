
from __future__ import annotations

import csv
import math
import os
import uuid

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


class ThresholdAnalysisError(RuntimeError):
    """Raised when threshold analysis fails."""


@dataclass(frozen=True, slots=True)
class ThresholdOperatingPoint:
    threshold: float
    precision: float
    recall: float
    f1_score: float
    false_positive_rate: float
    false_positives_per_1000_negatives: float
    true_positives: int
    true_negatives: int
    false_positives: int
    false_negatives: int


@dataclass(frozen=True, slots=True)
class ThresholdCurvePoint:
    threshold: float
    precision: float
    recall: float
    f1_score: float
    false_positive_rate: float
    false_positives_per_1000_negatives: float
    true_positives: int
    true_negatives: int
    false_positives: int
    false_negatives: int


@dataclass(frozen=True, slots=True)
class ThresholdAnalysisReport:
    row_count: int
    fraud_count: int
    fraud_prevalence: float
    maximum_f1: ThresholdOperatingPoint
    precision_constrained: dict[str, ThresholdOperatingPoint | None]
    recall_constrained: dict[str, ThresholdOperatingPoint | None]
    curve_point_count: int


@dataclass(frozen=True, slots=True)
class ThresholdAnalysisResult:
    report: ThresholdAnalysisReport
    curve: tuple[ThresholdCurvePoint, ...]


class ThresholdAnalyzer:
    """Analyze binary classification operating points from probabilities."""

    def __init__(
        self,
        precision_targets: tuple[float, ...] = (0.70, 0.80, 0.90),
        recall_targets: tuple[float, ...] = (0.50, 0.60, 0.70),
    ) -> None:
        self.precision_targets = self._validate_targets(
            precision_targets,
            "precision_targets",
        )
        self.recall_targets = self._validate_targets(
            recall_targets,
            "recall_targets",
        )

    @staticmethod
    def _validate_targets(
        targets: tuple[float, ...],
        name: str,
    ) -> tuple[float, ...]:
        if not isinstance(targets, tuple) or not targets:
            raise ValueError(
                f"{name} must be a non-empty tuple."
            )

        if len(set(targets)) != len(targets):
            raise ValueError(
                f"{name} must contain unique values."
            )

        for target in targets:
            if (
                isinstance(target, bool)
                or not isinstance(target, (int, float))
                or not math.isfinite(target)
                or not 0 < target <= 1
            ):
                raise ValueError(
                    f"{name} values must be finite and in (0, 1]."
                )

        return tuple(
            sorted(float(target) for target in targets)
        )

    def analyze(
        self,
        y_true: np.ndarray,
        y_probability: np.ndarray,
    ) -> ThresholdAnalysisResult:

        labels = np.asarray(y_true)
        probabilities = np.asarray(y_probability)

        self._validate_inputs(labels, probabilities)

        row_count = int(labels.size)
        fraud_count = int(np.count_nonzero(labels == 1))
        negative_count = row_count - fraud_count

        # Descending stable sort ensures cumulative counts represent
        # predictions made at probability >= threshold.
        order = np.argsort(
            -probabilities,
            kind="stable",
        )

        sorted_probabilities = probabilities[order]
        sorted_labels = labels[order].astype(
            np.int64,
            copy=False,
        )

        cumulative_tp = np.cumsum(
            sorted_labels,
            dtype=np.int64,
        )

        cumulative_predicted_positive = np.arange(
            1,
            row_count + 1,
            dtype=np.int64,
        )

        # Keep only the final row of each tied-score group.
        group_ends = np.flatnonzero(
            np.r_[
                sorted_probabilities[:-1]
                != sorted_probabilities[1:],
                True,
            ]
        )

        thresholds = sorted_probabilities[group_ends]
        true_positives = cumulative_tp[group_ends]
        predicted_positives = (
            cumulative_predicted_positive[group_ends]
        )

        false_positives = (
            predicted_positives - true_positives
        )
        false_negatives = fraud_count - true_positives
        true_negatives = negative_count - false_positives

        precision = np.divide(
            true_positives,
            predicted_positives,
            out=np.zeros_like(
                true_positives,
                dtype=np.float64,
            ),
            where=predicted_positives != 0,
        )

        recall = true_positives / fraud_count

        f1_denominator = precision + recall

        f1 = np.divide(
            2.0 * precision * recall,
            f1_denominator,
            out=np.zeros_like(precision),
            where=f1_denominator != 0,
        )

        # Include threshold 0.0 explicitly. Since probabilities
        # are in [0, 1], this represents predicting every row positive.
        if thresholds[-1] > 0.0:
            thresholds = np.append(
                thresholds,
                0.0,
            )
            true_positives = np.append(
                true_positives,
                fraud_count,
            )
            false_positives = np.append(
                false_positives,
                negative_count,
            )
            false_negatives = np.append(
                false_negatives,
                0,
            )
            true_negatives = np.append(
                true_negatives,
                0,
            )
            precision = np.append(
                precision,
                fraud_count / row_count,
            )
            recall = np.append(
                recall,
                1.0,
            )
            f1 = np.append(
                f1,
                2.0
                * (fraud_count / row_count)
                / ((fraud_count / row_count) + 1.0),
            )

        false_positive_rate = (
            false_positives.astype(np.float64)
            / negative_count
        )

        false_positives_per_1000_negatives = (
            false_positive_rate * 1000.0
        )

        curve = tuple(
            ThresholdCurvePoint(
                threshold=float(thresholds[index]),
                precision=float(precision[index]),
                recall=float(recall[index]),
                f1_score=float(f1[index]),
                false_positive_rate=float(
                    false_positive_rate[index]
                ),
                false_positives_per_1000_negatives=float(
                    false_positives_per_1000_negatives[index]
                ),
                true_positives=int(
                    true_positives[index]
                ),
                true_negatives=int(
                    true_negatives[index]
                ),
                false_positives=int(
                    false_positives[index]
                ),
                false_negatives=int(
                    false_negatives[index]
                ),
            )
            for index in range(thresholds.size)
        )

        # np.argmax selects the first maximum. Thresholds are
        # descending, so ties favor the more conservative threshold.
        maximum_f1_index = int(np.argmax(f1))

        maximum_f1 = self._operating_point(
            thresholds,
            precision,
            recall,
            f1,
            false_positive_rate,
            false_positives_per_1000_negatives,
            true_positives,
            true_negatives,
            false_positives,
            false_negatives,
            maximum_f1_index,
        )

        # Precision-constrained operating points:
        # maximize recall, then precision, then threshold.
        precision_constrained: dict[
            str,
            ThresholdOperatingPoint | None,
        ] = {}

        for target in self.precision_targets:
            eligible_indices = np.flatnonzero(
                precision >= target
            )

            if eligible_indices.size == 0:
                precision_constrained[
                    f"{target:.2f}"
                ] = None
                continue

            best_index = max(
                eligible_indices.tolist(),
                key=lambda index: (
                    recall[index],
                    precision[index],
                    thresholds[index],
                ),
            )

            precision_constrained[
                f"{target:.2f}"
            ] = self._operating_point(
                thresholds,
                precision,
                recall,
                f1,
                false_positive_rate,
                false_positives_per_1000_negatives,
                true_positives,
                true_negatives,
                false_positives,
                false_negatives,
                best_index,
            )

        # Recall-constrained operating points:
        # choose the highest threshold satisfying minimum recall.
        # This minimizes predicted positives while meeting the target.
        recall_constrained: dict[
            str,
            ThresholdOperatingPoint | None,
        ] = {}

        for target in self.recall_targets:
            eligible_indices = np.flatnonzero(
                recall >= target
            )

            if eligible_indices.size == 0:
                recall_constrained[
                    f"{target:.2f}"
                ] = None
                continue

            best_index = int(
                eligible_indices[
                    np.argmax(thresholds[eligible_indices])
                ]
            )

            recall_constrained[
                f"{target:.2f}"
            ] = self._operating_point(
                thresholds,
                precision,
                recall,
                f1,
                false_positive_rate,
                false_positives_per_1000_negatives,
                true_positives,
                true_negatives,
                false_positives,
                false_negatives,
                best_index,
            )

        report = ThresholdAnalysisReport(
            row_count=row_count,
            fraud_count=fraud_count,
            fraud_prevalence=fraud_count / row_count,
            maximum_f1=maximum_f1,
            precision_constrained=precision_constrained,
            recall_constrained=recall_constrained,
            curve_point_count=len(curve),
        )

        return ThresholdAnalysisResult(
            report=report,
            curve=curve,
        )

    @staticmethod
    def _operating_point(
        thresholds: np.ndarray,
        precision: np.ndarray,
        recall: np.ndarray,
        f1: np.ndarray,
        false_positive_rate: np.ndarray,
        false_positives_per_1000_negatives: np.ndarray,
        tp: np.ndarray,
        tn: np.ndarray,
        fp: np.ndarray,
        fn: np.ndarray,
        index: int,
    ) -> ThresholdOperatingPoint:

        return ThresholdOperatingPoint(
            threshold=float(thresholds[index]),
            precision=float(precision[index]),
            recall=float(recall[index]),
            f1_score=float(f1[index]),
            false_positive_rate=float(
                false_positive_rate[index]
            ),
            false_positives_per_1000_negatives=float(
                false_positives_per_1000_negatives[index]
            ),
            true_positives=int(tp[index]),
            true_negatives=int(tn[index]),
            false_positives=int(fp[index]),
            false_negatives=int(fn[index]),
        )

    @staticmethod
    def _validate_inputs(
        labels: np.ndarray,
        probabilities: np.ndarray,
    ) -> None:

        if labels.ndim != 1 or probabilities.ndim != 1:
            raise ThresholdAnalysisError(
                "Labels and probabilities must be one-dimensional."
            )

        if labels.size == 0 or labels.size != probabilities.size:
            raise ThresholdAnalysisError(
                "Labels and probabilities must have equal nonzero length."
            )

        if labels.dtype != np.uint8:
            raise ThresholdAnalysisError(
                "Labels must have uint8 dtype."
            )

        if not np.isin(labels, (0, 1)).all():
            raise ThresholdAnalysisError(
                "Labels must contain only binary values 0 and 1."
            )

        if np.unique(labels).size != 2:
            raise ThresholdAnalysisError(
                "Both classes must be present."
            )

        if not np.issubdtype(probabilities.dtype, np.number):
            raise ThresholdAnalysisError(
                "Probabilities must be numeric."
            )

        if not np.isfinite(probabilities).all():
            raise ThresholdAnalysisError(
                "Probabilities contain non-finite values."
            )

        if (
            (probabilities < 0).any()
            or (probabilities > 1).any()
        ):
            raise ThresholdAnalysisError(
                "Probabilities must be in [0, 1]."
            )

    @staticmethod
    def persist_curve(
        destination: Path,
        curve: tuple[ThresholdCurvePoint, ...],
    ) -> None:

        if (
            not isinstance(destination, Path)
            or not destination.is_absolute()
        ):
            raise ValueError(
                "destination must be an absolute Path."
            )

        if destination.exists():
            raise FileExistsError(destination)

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary_path = destination.with_name(
            f".{destination.stem}.{uuid.uuid4().hex}.tmp"
        )

        fieldnames = [
            "threshold",
            "precision",
            "recall",
            "f1_score",
            "false_positive_rate",
            "false_positives_per_1000_negatives",
            "true_positives",
            "true_negatives",
            "false_positives",
            "false_negatives",
        ]

        try:
            with temporary_path.open(
                "w",
                newline="",
                encoding="utf-8",
            ) as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=fieldnames,
                )
                writer.writeheader()

                for point in curve:
                    writer.writerow(asdict(point))

                file.flush()
                os.fsync(file.fileno())

            os.replace(
                temporary_path,
                destination,
            )

        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise
