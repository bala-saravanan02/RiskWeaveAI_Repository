
from __future__ import annotations

from fraud_detection_ml_service.runs import required_execution_id

import csv
import json
import math
import os
import tempfile
import uuid

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from sklearn.metrics import (
    average_precision_score,
    log_loss,
    roc_auc_score,
)


class TemporalScoreDriftError(RuntimeError):
    """Raised when temporal score-drift analysis fails."""


ETL_EXECUTION_ID = required_execution_id("FRAUD_ETL_EXECUTION_ID")
TRAINING_EXECUTION_ID = required_execution_id("FRAUD_TRAINING_EXECUTION_ID")
EVALUATION_EXECUTION_ID = required_execution_id("FRAUD_EVALUATION_EXECUTION_ID")

TRAINING_CUTOFF = 10_437_996
VALIDATION_CUTOFF = 12_192_842

TRAINING_ROWS = 413_378
VALIDATION_ROWS = 59_054
HOLDOUT_ROWS = 118_108

WINDOW_COUNT = 4

THRESHOLDS = {
    "precision_80": 0.28070651650087713,
    "maximum_f1": 0.2444487156358568,
    "recall_60": 0.13768888137368204,
}

SCORE_QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)


@dataclass(frozen=True, slots=True)
class ScoreDistribution:
    count: int
    mean: float
    standard_deviation: float
    minimum: float
    maximum: float
    quantiles: dict[str, float]


@dataclass(frozen=True, slots=True)
class ThresholdDiagnostic:
    threshold: float
    alert_count: int
    alert_rate: float
    precision: float
    recall: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int


@dataclass(frozen=True, slots=True)
class TemporalScoreWindow:
    window: int
    row_count: int
    fraud_count: int
    fraud_prevalence: float

    roc_auc: float
    average_precision: float
    brier_score: float
    log_loss: float

    fraud_scores: ScoreDistribution
    legitimate_scores: ScoreDistribution
    overall_scores: ScoreDistribution

    thresholds: dict[str, ThresholdDiagnostic]

    start_transaction_dt: int
    end_transaction_dt: int


def _atomic_write_json(
    path: Path,
    payload: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_name(
        f".{path.name}.{uuid.uuid4().hex}.tmp"
    )

    try:
        with temporary_path.open("x", encoding="utf-8") as file:
            json.dump(
                payload,
                file,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary_path, path)

    finally:
        temporary_path.unlink(missing_ok=True)


def _atomic_write_csv(
    path: Path,
    records: list[dict[str, Any]],
) -> None:
    if not records:
        raise TemporalScoreDriftError(
            "Cannot persist an empty diagnostic CSV."
        )

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_name(
        f".{path.name}.{uuid.uuid4().hex}.tmp"
    )

    try:
        with temporary_path.open(
            "x",
            encoding="utf-8",
            newline="",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(records[0]),
                extrasaction="raise",
            )
            writer.writeheader()
            writer.writerows(records)

            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary_path, path)

    finally:
        temporary_path.unlink(missing_ok=True)


class TemporalScoreDriftAnalyzer:
    """Analyze ranking, score distributions and alert behavior over time."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()

        data_root = self.project_root / "data"

        self.feature_root = (
            data_root
            / "processed"
            / "ieee_cis"
            / "model_features"
            / ETL_EXECUTION_ID
            / "temporal_70_10_20"
        )

        self.source_path = (
            data_root
            / "processed"
            / "ieee_cis"
            / ETL_EXECUTION_ID
            / "train_features.parquet"
        )

        self.training_root = (
            data_root
            / "models"
            / "ieee_cis"
            / "lightgbm_baseline_temporal_70_10_20"
            / TRAINING_EXECUTION_ID
        )

        self.evaluation_root = (
            data_root
            / "models"
            / "ieee_cis"
            / "lightgbm_baseline_temporal_70_10_20_evaluations"
            / EVALUATION_EXECUTION_ID
        )

        self.output_root = (
            data_root
            / "models"
            / "ieee_cis"
            / "lightgbm_baseline_temporal_70_10_20_score_drift"
        )

    @staticmethod
    def _load_json(path: Path) -> dict[str, Any]:
        if not path.is_file():
            raise FileNotFoundError(path)

        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)

        if not isinstance(payload, dict):
            raise TemporalScoreDriftError(
                f"Expected JSON object: {path}"
            )

        return payload

    def _validate_provenance(self) -> dict[str, Any]:
        training_manifest = self._load_json(
            self.training_root / "execution_manifest.json"
        )

        evaluation_manifest = self._load_json(
            self.evaluation_root / "execution_manifest.json"
        )

        if (
            training_manifest.get("execution_id")
            != TRAINING_EXECUTION_ID
            or training_manifest.get("status") != "completed"
            or training_manifest.get("source_etl_execution_id")
            != ETL_EXECUTION_ID
        ):
            raise TemporalScoreDriftError(
                "Training execution provenance validation failed."
            )

        if (
            evaluation_manifest.get("execution_id")
            != EVALUATION_EXECUTION_ID
            or evaluation_manifest.get("status") != "completed"
            or evaluation_manifest.get("source_etl_execution_id")
            != ETL_EXECUTION_ID
        ):
            raise TemporalScoreDriftError(
                "Evaluation execution provenance validation failed."
            )

        configuration = evaluation_manifest.get("configuration", {})

        expected = {
            "training_execution_id": TRAINING_EXECUTION_ID,
            "source_etl_execution_id": ETL_EXECUTION_ID,
            "split_version": "temporal_70_10_20",
            "training_cutoff_transaction_dt": TRAINING_CUTOFF,
            "validation_cutoff_transaction_dt": VALIDATION_CUTOFF,
            "training_rows": TRAINING_ROWS,
            "validation_rows": VALIDATION_ROWS,
            "holdout_rows": HOLDOUT_ROWS,
            "holdout_evaluated": False,
        }

        for key, value in expected.items():
            if configuration.get(key) != value:
                raise TemporalScoreDriftError(
                    f"Evaluation provenance mismatch: {key}"
                )

        if (
            evaluation_manifest.get("details", {}).get(
                "holdout_evaluated"
            )
            is not False
        ):
            raise TemporalScoreDriftError(
                "Holdout evaluation must remain disabled."
            )

        expected_prediction_path = (
            self.evaluation_root
            / "metrics"
            / "validation_predictions.npy"
        )

        recorded_prediction_path = (
            evaluation_manifest.get("details", {}).get(
                "predictions_path"
            )
        )

        if (
            recorded_prediction_path is not None
            and Path(recorded_prediction_path).resolve()
            != expected_prediction_path.resolve()
        ):
            raise TemporalScoreDriftError(
                "Prediction artifact path differs from evaluation manifest."
            )

        return {
            "training_execution_id": TRAINING_EXECUTION_ID,
            "evaluation_execution_id": EVALUATION_EXECUTION_ID,
            "source_etl_execution_id": ETL_EXECUTION_ID,
            "split_version": "temporal_70_10_20",
            "holdout_evaluated": False,
        }

    def _load_arrays(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        paths = {
            "predictions": (
                self.evaluation_root
                / "metrics"
                / "validation_predictions.npy"
            ),
            "labels": self.feature_root / "validation_labels.npy",
            "transaction_ids": (
                self.feature_root / "validation_transaction_ids.npy"
            ),
            "source": self.source_path,
        }

        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(path)

        predictions = np.load(
            paths["predictions"],
            mmap_mode="r",
            allow_pickle=False,
        )

        labels = np.load(
            paths["labels"],
            mmap_mode="r",
            allow_pickle=False,
        )

        transaction_ids = np.load(
            paths["transaction_ids"],
            mmap_mode="r",
            allow_pickle=False,
        )

        expected_shape = (VALIDATION_ROWS,)

        for name, array in (
            ("predictions", predictions),
            ("labels", labels),
            ("transaction_ids", transaction_ids),
        ):
            if array.shape != expected_shape:
                raise TemporalScoreDriftError(
                    f"{name} has invalid shape: {array.shape}"
                )

        if predictions.dtype.kind != "f":
            raise TemporalScoreDriftError(
                "Predictions must have floating-point dtype."
            )

        if (
            not np.isfinite(predictions).all()
            or (predictions < 0).any()
            or (predictions > 1).any()
        ):
            raise TemporalScoreDriftError(
                "Invalid prediction probabilities."
            )

        if labels.dtype.kind not in "iu":
            raise TemporalScoreDriftError(
                "Labels must have integer dtype."
            )

        if not np.isin(labels, (0, 1)).all():
            raise TemporalScoreDriftError(
                "Labels must be binary."
            )

        if np.unique(labels).size != 2:
            raise TemporalScoreDriftError(
                "Both label classes must be present."
            )

        if transaction_ids.dtype.kind not in "iu":
            raise TemporalScoreDriftError(
                "Transaction IDs must have integer dtype."
            )

        if np.unique(transaction_ids).size != VALIDATION_ROWS:
            raise TemporalScoreDriftError(
                "Validation transaction IDs are not unique."
            )

        print("VALIDATION ARRAY INTEGRITY: PASS")
        print(f"Rows: {VALIDATION_ROWS:,}")
        print(f"Fraud: {int(np.sum(labels)):,}")

        return predictions, labels, transaction_ids

    def _recover_chronological_order(
        self,
        transaction_ids: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Recover source timestamps and verify one-to-one ID membership."""

        with tempfile.TemporaryDirectory() as temporary_directory:
            ids_path = Path(temporary_directory) / "validation_ids.csv"

            with ids_path.open(
                "w",
                encoding="utf-8",
                newline="",
            ) as file:
                writer = csv.writer(file)
                writer.writerow(["row_index", "TransactionID"])

                writer.writerows(
                    (index, int(transaction_id))
                    for index, transaction_id in enumerate(
                        transaction_ids
                    )
                )

            connection = duckdb.connect(":memory:")

            try:
                connection.execute("SET threads = 1")
                connection.execute("SET memory_limit = '512MB'")

                result = connection.execute(
                    """
                    SELECT
                        v.row_index,
                        v.TransactionID,
                        TRY_CAST(f.TransactionDT AS BIGINT)
                            AS transaction_dt
                    FROM read_csv(
                        ?,
                        header = true,
                        columns = {
                            'row_index': 'BIGINT',
                            'TransactionID': 'BIGINT'
                        }
                    ) AS v
                    INNER JOIN read_parquet(?) AS f
                        ON v.TransactionID =
                           TRY_CAST(f.TransactionID AS BIGINT)
                    ORDER BY
                        TRY_CAST(f.TransactionDT AS BIGINT),
                        TRY_CAST(f.TransactionID AS BIGINT)
                    """,
                    [str(ids_path), str(self.source_path)],
                ).fetchall()

            finally:
                connection.close()

        if len(result) != VALIDATION_ROWS:
            raise TemporalScoreDriftError(
                "Source join did not return all validation rows."
            )

        indices = np.asarray(
            [row[0] for row in result],
            dtype=np.int64,
        )

        joined_ids = np.asarray(
            [row[1] for row in result],
            dtype=np.int64,
        )

        timestamps = np.asarray(
            [row[2] for row in result],
            dtype=np.int64,
        )

        if not np.array_equal(
            np.sort(indices),
            np.arange(VALIDATION_ROWS),
        ):
            raise TemporalScoreDriftError(
                "Source join contains missing or duplicate array indices."
            )

        if not np.array_equal(
            joined_ids,
            np.asarray(transaction_ids, dtype=np.int64)[indices],
        ):
            raise TemporalScoreDriftError(
                "Source join transaction ID alignment failed."
            )

        if np.any(np.diff(timestamps) < 0):
            raise TemporalScoreDriftError(
                "Recovered timestamps are not chronological."
            )

        if (
            np.any(timestamps <= TRAINING_CUTOFF)
            or np.any(timestamps > VALIDATION_CUTOFF)
        ):
            raise TemporalScoreDriftError(
                "Recovered rows violate validation time boundaries."
            )

        print("CHRONOLOGICAL ORDER RECOVERY: PASS")
        print(f"First timestamp: {int(timestamps[0])}")
        print(f"Last timestamp: {int(timestamps[-1])}")

        return indices, timestamps

    @staticmethod
    def _distribution(scores: np.ndarray) -> ScoreDistribution:
        if scores.size == 0:
            raise TemporalScoreDriftError(
                "Cannot calculate an empty score distribution."
            )

        quantiles = np.quantile(
            scores,
            SCORE_QUANTILES,
        )

        return ScoreDistribution(
            count=int(scores.size),
            mean=float(np.mean(scores, dtype=np.float64)),
            standard_deviation=float(
                np.std(scores, dtype=np.float64)
            ),
            minimum=float(np.min(scores)),
            maximum=float(np.max(scores)),
            quantiles={
                f"q{int(q * 100):02d}": float(value)
                for q, value in zip(
                    SCORE_QUANTILES,
                    quantiles,
                    strict=True,
                )
            },
        )

    @staticmethod
    def _threshold_diagnostic(
        labels: np.ndarray,
        scores: np.ndarray,
        threshold: float,
    ) -> ThresholdDiagnostic:
        predicted = scores >= threshold

        positive = labels == 1
        negative = labels == 0

        tp = int(np.count_nonzero(predicted & positive))
        fp = int(np.count_nonzero(predicted & negative))
        tn = int(np.count_nonzero(~predicted & negative))
        fn = int(np.count_nonzero(~predicted & positive))

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        return ThresholdDiagnostic(
            threshold=threshold,
            alert_count=tp + fp,
            alert_rate=float(np.mean(predicted)),
            precision=precision,
            recall=recall,
            true_positives=tp,
            false_positives=fp,
            true_negatives=tn,
            false_negatives=fn,
        )

    def _calculate_window(
        self,
        window: int,
        labels: np.ndarray,
        scores: np.ndarray,
        timestamps: np.ndarray,
    ) -> TemporalScoreWindow:
        labels = np.asarray(labels, dtype=np.uint8)
        scores = np.asarray(scores, dtype=np.float64)

        fraud = scores[labels == 1]
        legitimate = scores[labels == 0]

        if fraud.size == 0 or legitimate.size == 0:
            raise TemporalScoreDriftError(
                f"Window {window} does not contain both classes."
            )

        roc_auc = float(roc_auc_score(labels, scores))
        average_precision = float(
            average_precision_score(labels, scores)
        )
        brier = float(np.mean((scores - labels) ** 2))
        cross_entropy = float(
            log_loss(labels, scores, labels=[0, 1])
        )

        metrics = (
            roc_auc,
            average_precision,
            brier,
            cross_entropy,
        )

        if not all(math.isfinite(value) for value in metrics):
            raise TemporalScoreDriftError(
                f"Window {window} generated non-finite metrics."
            )

        thresholds = {
            policy: self._threshold_diagnostic(
                labels,
                scores,
                threshold,
            )
            for policy, threshold in THRESHOLDS.items()
        }

        return TemporalScoreWindow(
            window=window,
            row_count=int(labels.size),
            fraud_count=int(fraud.size),
            fraud_prevalence=float(np.mean(labels)),
            roc_auc=roc_auc,
            average_precision=average_precision,
            brier_score=brier,
            log_loss=cross_entropy,
            fraud_scores=self._distribution(fraud),
            legitimate_scores=self._distribution(legitimate),
            overall_scores=self._distribution(scores),
            thresholds=thresholds,
            start_transaction_dt=int(timestamps[0]),
            end_transaction_dt=int(timestamps[-1]),
        )

    @staticmethod
    def _flatten_window(
        window: TemporalScoreWindow,
    ) -> dict[str, Any]:
        record: dict[str, Any] = {
            "window": window.window,
            "row_count": window.row_count,
            "fraud_count": window.fraud_count,
            "fraud_prevalence": window.fraud_prevalence,
            "roc_auc": window.roc_auc,
            "average_precision": window.average_precision,
            "brier_score": window.brier_score,
            "log_loss": window.log_loss,
            "fraud_score_mean": window.fraud_scores.mean,
            "fraud_score_std": window.fraud_scores.standard_deviation,
            "legitimate_score_mean": window.legitimate_scores.mean,
            "legitimate_score_std": (
                window.legitimate_scores.standard_deviation
            ),
            "overall_score_mean": window.overall_scores.mean,
            "overall_score_std": (
                window.overall_scores.standard_deviation
            ),
            "start_transaction_dt": window.start_transaction_dt,
            "end_transaction_dt": window.end_transaction_dt,
        }

        for policy, diagnostic in window.thresholds.items():
            prefix = policy

            record[f"{prefix}_threshold"] = diagnostic.threshold
            record[f"{prefix}_alert_count"] = diagnostic.alert_count
            record[f"{prefix}_alert_rate"] = diagnostic.alert_rate
            record[f"{prefix}_precision"] = diagnostic.precision
            record[f"{prefix}_recall"] = diagnostic.recall
            record[f"{prefix}_true_positives"] = (
                diagnostic.true_positives
            )
            record[f"{prefix}_false_positives"] = (
                diagnostic.false_positives
            )
            record[f"{prefix}_true_negatives"] = (
                diagnostic.true_negatives
            )
            record[f"{prefix}_false_negatives"] = (
                diagnostic.false_negatives
            )

        for class_name, distribution in (
            ("fraud", window.fraud_scores),
            ("legitimate", window.legitimate_scores),
            ("overall", window.overall_scores),
        ):
            for quantile, value in distribution.quantiles.items():
                record[f"{class_name}_{quantile}"] = value

        return record

    def run(self) -> Path:
        if not self.project_root.is_dir():
            raise FileNotFoundError(self.project_root)

        provenance = self._validate_provenance()

        predictions, labels, transaction_ids = self._load_arrays()

        indices, timestamps = self._recover_chronological_order(
            transaction_ids
        )

        ordered_predictions = np.asarray(
            predictions[indices],
            dtype=np.float64,
        )

        ordered_labels = np.asarray(
            labels[indices],
            dtype=np.uint8,
        )

        windows: list[TemporalScoreWindow] = []

        boundaries = np.linspace(
            0,
            VALIDATION_ROWS,
            WINDOW_COUNT + 1,
            dtype=np.int64,
        )

        for window_number in range(WINDOW_COUNT):
            start = int(boundaries[window_number])
            end = int(boundaries[window_number + 1])

            result = self._calculate_window(
                window=window_number + 1,
                labels=ordered_labels[start:end],
                scores=ordered_predictions[start:end],
                timestamps=timestamps[start:end],
            )

            windows.append(result)

            print(
                f"Window={result.window} "
                f"Rows={result.row_count:,} "
                f"Fraud={result.fraud_count:,} "
                f"ROC-AUC={result.roc_auc:.6f} "
                f"AP={result.average_precision:.6f} "
                f"Brier={result.brier_score:.6f} "
                f"LogLoss={result.log_loss:.6f}"
            )

            print(
                f"  Fraud score mean={result.fraud_scores.mean:.6f} "
                f"Legitimate score mean="
                f"{result.legitimate_scores.mean:.6f}"
            )

            for policy, diagnostic in result.thresholds.items():
                print(
                    f"  {policy}: alerts={diagnostic.alert_count:,} "
                    f"alert_rate={diagnostic.alert_rate:.4%} "
                    f"precision={diagnostic.precision:.4%} "
                    f"recall={diagnostic.recall:.4%}"
                )

        analysis_id = uuid.uuid4().hex
        output_directory = self.output_root / analysis_id

        output_directory.mkdir(parents=True, exist_ok=False)

        report_path = (
            output_directory / "temporal_score_drift_report.json"
        )

        csv_path = (
            output_directory / "temporal_score_drift_metrics.csv"
        )

        report = {
            "analysis_id": analysis_id,
            "analysis_type": "temporal_score_drift",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "provenance": provenance,
            "window_count": WINDOW_COUNT,
            "validation_rows": VALIDATION_ROWS,
            "thresholds_frozen_globally": True,
            "thresholds": THRESHOLDS,
            "holdout_evaluated": False,
            "windows": [asdict(window) for window in windows],
            "limitations": [
                (
                    "The validation partition was used for early stopping "
                    "and threshold selection."
                ),
                (
                    "Temporal windows are diagnostic subdivisions of "
                    "one validation partition, not independent test sets."
                ),
                (
                    "Score-distribution movement does not independently "
                    "establish concept drift."
                ),
                (
                    "Brier score and log loss assess probabilistic "
                    "prediction quality but do not alone establish "
                    "calibration."
                ),
            ],
        }

        _atomic_write_json(report_path, report)

        _atomic_write_csv(
            csv_path,
            [self._flatten_window(window) for window in windows],
        )

        manifest = {
            "analysis_id": analysis_id,
            "analysis_type": "temporal_score_drift",
            "status": "completed",
            "training_execution_id": TRAINING_EXECUTION_ID,
            "evaluation_execution_id": EVALUATION_EXECUTION_ID,
            "source_etl_execution_id": ETL_EXECUTION_ID,
            "validation_rows": VALIDATION_ROWS,
            "window_count": WINDOW_COUNT,
            "holdout_evaluated": False,
            "thresholds": THRESHOLDS,
            "report_path": str(report_path.resolve()),
            "csv_path": str(csv_path.resolve()),
        }

        _atomic_write_json(
            output_directory / "analysis_manifest.json",
            manifest,
        )

        print("\n========== ANALYSIS COMPLETED ==========")
        print(f"Output directory: {output_directory.resolve()}")

        return output_directory


def main() -> None:
    project_root = Path(__file__).resolve().parents[4]

    analyzer = TemporalScoreDriftAnalyzer(
        project_root=project_root,
    )

    analyzer.run()


if __name__ == "__main__":
    main()
