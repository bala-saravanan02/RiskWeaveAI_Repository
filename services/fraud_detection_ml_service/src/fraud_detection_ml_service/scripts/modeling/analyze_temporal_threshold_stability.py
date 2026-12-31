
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


class TemporalStabilityAnalysisError(RuntimeError):
    """Raised when temporal stability analysis fails."""


ROOT = Path(__file__).resolve().parents[4] / "data"

ETL_EXECUTION_ID = (
    required_execution_id("FRAUD_ETL_EXECUTION_ID")
)

TRAINING_EXECUTION_ID = (
    required_execution_id("FRAUD_TRAINING_EXECUTION_ID")
)

EVALUATION_EXECUTION_ID = (
    required_execution_id("FRAUD_EVALUATION_EXECUTION_ID")
)

TRAINING_CUTOFF = 10_437_996
VALIDATION_CUTOFF = 12_192_842

VALIDATION_ROWS = 59_054
WINDOW_COUNT = 4

PRECISION_80_THRESHOLD = 0.28070651650087713
MAXIMUM_F1_THRESHOLD = 0.2444487156358568
RECALL_60_THRESHOLD = 0.13768888137368204

THRESHOLDS = {
    "precision_80": PRECISION_80_THRESHOLD,
    "maximum_f1": MAXIMUM_F1_THRESHOLD,
    "recall_60": RECALL_60_THRESHOLD,
}


@dataclass(frozen=True, slots=True)
class TemporalWindowMetrics:
    window: int
    threshold_policy: str
    threshold: float
    row_count: int
    fraud_count: int
    fraud_prevalence: float
    precision: float
    recall: float
    f1_score: float
    false_positive_rate: float
    false_positives_per_1000_negatives: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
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
        with temporary_path.open(
            "x",
            encoding="utf-8",
        ) as file:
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
        raise TemporalStabilityAnalysisError(
            "Cannot persist an empty CSV report."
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


class TemporalThresholdStabilityAnalyzer:
    """Analyze fixed operating thresholds across chronological windows."""

    def __init__(
        self,
        project_root: Path,
    ) -> None:
        self.project_root = project_root.resolve()

        self.feature_root = (
            self.project_root
            / ROOT
            / "processed"
            / "ieee_cis"
            / "model_features"
            / ETL_EXECUTION_ID
            / "temporal_70_10_20"
        )

        self.etl_feature_path = (
            self.project_root
            / ROOT
            / "processed"
            / "ieee_cis"
            / ETL_EXECUTION_ID
            / "train_features.parquet"
        )

        self.training_root = (
            self.project_root
            / ROOT
            / "models"
            / "ieee_cis"
            / "lightgbm_baseline_temporal_70_10_20"
            / TRAINING_EXECUTION_ID
        )

        self.evaluation_root = (
            self.project_root
            / ROOT
            / "models"
            / "ieee_cis"
            / "lightgbm_baseline_temporal_70_10_20_evaluations"
            / EVALUATION_EXECUTION_ID
        )

        self.output_root = (
            self.project_root
            / ROOT
            / "models"
            / "ieee_cis"
            / "lightgbm_baseline_temporal_70_10_20_stability"
        )

    def _load_json(self, path: Path) -> dict[str, Any]:
        if not path.is_file():
            raise FileNotFoundError(path)

        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)

        if not isinstance(payload, dict):
            raise TemporalStabilityAnalysisError(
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

        if training_manifest.get("execution_id") != TRAINING_EXECUTION_ID:
            raise TemporalStabilityAnalysisError(
                "Training execution ID mismatch."
            )

        if training_manifest.get("status") != "completed":
            raise TemporalStabilityAnalysisError(
                "Training execution is not completed."
            )

        if training_manifest.get(
            "source_etl_execution_id"
        ) != ETL_EXECUTION_ID:
            raise TemporalStabilityAnalysisError(
                "Training source ETL mismatch."
            )

        if evaluation_manifest.get(
            "execution_id"
        ) != EVALUATION_EXECUTION_ID:
            raise TemporalStabilityAnalysisError(
                "Evaluation execution ID mismatch."
            )

        if evaluation_manifest.get("status") != "completed":
            raise TemporalStabilityAnalysisError(
                "Evaluation execution is not completed."
            )

        if evaluation_manifest.get(
            "source_etl_execution_id"
        ) != ETL_EXECUTION_ID:
            raise TemporalStabilityAnalysisError(
                "Evaluation source ETL mismatch."
            )

        configuration = evaluation_manifest.get(
            "configuration",
            {},
        )

        expected_configuration = {
            "training_execution_id": TRAINING_EXECUTION_ID,
            "source_etl_execution_id": ETL_EXECUTION_ID,
            "split_version": "temporal_70_10_20",
            "training_cutoff_transaction_dt": TRAINING_CUTOFF,
            "validation_cutoff_transaction_dt": VALIDATION_CUTOFF,
            "training_rows": 413_378,
            "validation_rows": VALIDATION_ROWS,
            "holdout_rows": 118_108,
            "holdout_evaluated": False,
        }

        for key, expected in expected_configuration.items():
            if configuration.get(key) != expected:
                raise TemporalStabilityAnalysisError(
                    f"Evaluation configuration mismatch: {key}"
                )

        details = evaluation_manifest.get("details", {})

        if details.get("holdout_evaluated") is not False:
            raise TemporalStabilityAnalysisError(
                "Unexpected holdout evaluation."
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
        prediction_path = (
            self.evaluation_root
            / "metrics"
            / "validation_predictions.npy"
        )

        labels_path = (
            self.feature_root
            / "validation_labels.npy"
        )

        transaction_ids_path = (
            self.feature_root
            / "validation_transaction_ids.npy"
        )

        for path in (
            prediction_path,
            labels_path,
            transaction_ids_path,
            self.etl_feature_path,
        ):
            if not path.is_file():
                raise FileNotFoundError(path)

        predictions = np.load(
            prediction_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        labels = np.load(
            labels_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        transaction_ids = np.load(
            transaction_ids_path,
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
                raise TemporalStabilityAnalysisError(
                    f"{name}: expected {expected_shape}, "
                    f"received {array.shape}."
                )

        if predictions.dtype.kind != "f":
            raise TemporalStabilityAnalysisError(
                "Predictions must have a floating-point dtype."
            )

        if not np.isfinite(predictions).all():
            raise TemporalStabilityAnalysisError(
                "Predictions contain non-finite values."
            )

        if (
            (predictions < 0.0).any()
            or (predictions > 1.0).any()
        ):
            raise TemporalStabilityAnalysisError(
                "Predictions must be in [0, 1]."
            )

        if labels.dtype.kind not in "iu":
            raise TemporalStabilityAnalysisError(
                "Labels must use an integer dtype."
            )

        if not np.isin(labels, [0, 1]).all():
            raise TemporalStabilityAnalysisError(
                "Labels must be binary."
            )

        if int(np.sum(labels)) == 0 or int(
            np.sum(labels)
        ) == VALIDATION_ROWS:
            raise TemporalStabilityAnalysisError(
                "Validation labels must contain both classes."
            )

        if transaction_ids.dtype.kind not in "iu":
            raise TemporalStabilityAnalysisError(
                "Transaction IDs must use an integer dtype."
            )

        if len(np.unique(transaction_ids)) != VALIDATION_ROWS:
            raise TemporalStabilityAnalysisError(
                "Validation transaction IDs are not unique."
            )

        print("VALIDATION ARRAY INTEGRITY: PASS")
        print(f"Rows: {VALIDATION_ROWS:,}")
        print(f"Fraud: {int(np.sum(labels)):,}")
        print(f"Fraud prevalence: {np.mean(labels):.6%}")

        return predictions, labels, transaction_ids

    def _recover_chronological_order(
        self,
        transaction_ids: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Recover exact source timestamps and preserve array alignment."""

        with tempfile.TemporaryDirectory() as temp_dir:
            ids_csv = Path(temp_dir) / "validation_ids.csv"

            with ids_csv.open(
                "w",
                encoding="utf-8",
                newline="",
            ) as file:
                writer = csv.writer(file)
                writer.writerow(
                    ["row_index", "TransactionID"]
                )

                writer.writerows(
                    (
                        index,
                        int(transaction_id),
                    )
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
                    [
                        str(ids_csv),
                        str(self.etl_feature_path),
                    ],
                ).fetchall()

            finally:
                connection.close()

        if len(result) != VALIDATION_ROWS:
            raise TemporalStabilityAnalysisError(
                "Source timestamp join did not return every "
                "validation transaction."
            )

        chronological_indices = np.asarray(
            [row[0] for row in result],
            dtype=np.int64,
        )

        timestamps = np.asarray(
            [row[1] for row in result],
            dtype=np.int64,
        )

        if np.any(chronological_indices < 0) or np.any(
            chronological_indices >= VALIDATION_ROWS
        ):
            raise TemporalStabilityAnalysisError(
                "Invalid recovered row index."
            )

        if len(np.unique(chronological_indices)) != VALIDATION_ROWS:
            raise TemporalStabilityAnalysisError(
                "Recovered row indices are not unique."
            )

        if not np.array_equal(
            np.sort(chronological_indices),
            np.arange(VALIDATION_ROWS),
        ):
            raise TemporalStabilityAnalysisError(
                "Recovered row indices are incomplete."
            )

        if np.any(np.diff(timestamps) < 0):
            raise TemporalStabilityAnalysisError(
                "Recovered timestamps are not chronological."
            )

        if np.any(timestamps <= TRAINING_CUTOFF):
            raise TemporalStabilityAnalysisError(
                "Training-period rows detected in validation."
            )

        if np.any(timestamps > VALIDATION_CUTOFF):
            raise TemporalStabilityAnalysisError(
                "Rows exceed the validation temporal cutoff."
            )

        print("CHRONOLOGICAL ORDER RECOVERY: PASS")
        print(f"First timestamp: {int(timestamps[0])}")
        print(f"Last timestamp: {int(timestamps[-1])}")

        return chronological_indices, timestamps

    @staticmethod
    def _calculate_metrics(
        labels: np.ndarray,
        predictions: np.ndarray,
        threshold: float,
        window: int,
        policy: str,
        start_transaction_dt: int,
        end_transaction_dt: int,
    ) -> TemporalWindowMetrics:
        predicted = predictions >= threshold

        actual_positive = labels == 1
        actual_negative = labels == 0

        true_positive = int(
            np.count_nonzero(predicted & actual_positive)
        )

        false_positive = int(
            np.count_nonzero(predicted & actual_negative)
        )

        true_negative = int(
            np.count_nonzero(~predicted & actual_negative)
        )

        false_negative = int(
            np.count_nonzero(~predicted & actual_positive)
        )

        fraud_count = true_positive + false_negative
        negative_count = true_negative + false_positive

        precision_denominator = true_positive + false_positive
        recall_denominator = fraud_count

        precision = (
            true_positive / precision_denominator
            if precision_denominator
            else 0.0
        )

        recall = (
            true_positive / recall_denominator
            if recall_denominator
            else 0.0
        )

        f1_score = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        false_positive_rate = (
            false_positive / negative_count
            if negative_count
            else 0.0
        )

        fp_per_1000 = false_positive_rate * 1000.0

        values = (
            precision,
            recall,
            f1_score,
            false_positive_rate,
            fp_per_1000,
        )

        if not all(math.isfinite(value) for value in values):
            raise TemporalStabilityAnalysisError(
                "Non-finite window metric generated."
            )

        return TemporalWindowMetrics(
            window=window,
            threshold_policy=policy,
            threshold=threshold,
            row_count=int(labels.size),
            fraud_count=fraud_count,
            fraud_prevalence=fraud_count / labels.size,
            precision=precision,
            recall=recall,
            f1_score=f1_score,
            false_positive_rate=false_positive_rate,
            false_positives_per_1000_negatives=fp_per_1000,
            true_positives=true_positive,
            false_positives=false_positive,
            true_negatives=true_negative,
            false_negatives=false_negative,
            start_transaction_dt=start_transaction_dt,
            end_transaction_dt=end_transaction_dt,
        )

    def run(self) -> Path:
        if not self.project_root.is_dir():
            raise FileNotFoundError(self.project_root)

        provenance = self._validate_provenance()

        predictions, labels, transaction_ids = (
            self._load_arrays()
        )

        chronological_indices, timestamps = (
            self._recover_chronological_order(
                transaction_ids
            )
        )

        ordered_predictions = np.asarray(
            predictions[chronological_indices],
            dtype=np.float64,
        )

        ordered_labels = np.asarray(
            labels[chronological_indices],
            dtype=np.uint8,
        )

        boundaries = np.linspace(
            0,
            VALIDATION_ROWS,
            WINDOW_COUNT + 1,
            dtype=np.int64,
        )

        records: list[TemporalWindowMetrics] = []

        print("\n========== TEMPORAL THRESHOLD STABILITY ==========")

        for window_index in range(WINDOW_COUNT):
            start = int(boundaries[window_index])
            end = int(boundaries[window_index + 1])

            window_labels = ordered_labels[start:end]
            window_predictions = ordered_predictions[start:end]
            window_timestamps = timestamps[start:end]

            if len(np.unique(window_labels)) != 2:
                raise TemporalStabilityAnalysisError(
                    f"Window {window_index + 1} does not contain "
                    "both classes."
                )

            for policy, threshold in THRESHOLDS.items():
                metrics = self._calculate_metrics(
                    labels=window_labels,
                    predictions=window_predictions,
                    threshold=threshold,
                    window=window_index + 1,
                    policy=policy,
                    start_transaction_dt=int(
                        window_timestamps[0]
                    ),
                    end_transaction_dt=int(
                        window_timestamps[-1]
                    ),
                )

                records.append(metrics)

                print(
                    f"\nWindow={metrics.window} "
                    f"Policy={metrics.threshold_policy}"
                )
                print(
                    f"Rows={metrics.row_count:,} "
                    f"Fraud={metrics.fraud_count:,} "
                    f"Prevalence={metrics.fraud_prevalence:.4%}"
                )
                print(
                    f"Threshold={metrics.threshold:.8f} "
                    f"Precision={metrics.precision:.4%} "
                    f"Recall={metrics.recall:.4%} "
                    f"F1={metrics.f1_score:.6f}"
                )
                print(
                    f"TP={metrics.true_positives} "
                    f"FP={metrics.false_positives} "
                    f"TN={metrics.true_negatives} "
                    f"FN={metrics.false_negatives} "
                    f"FP/1000={metrics.false_positives_per_1000_negatives:.4f}"
                )

        output_directory = (
            self.output_root / uuid.uuid4().hex
        )

        output_directory.mkdir(
            parents=True,
            exist_ok=False,
        )

        report = {
            "analysis_type": "temporal_threshold_stability",
            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "provenance": provenance,
            "validation_rows": VALIDATION_ROWS,
            "window_count": WINDOW_COUNT,
            "window_sizes": [
                int(boundaries[index + 1] - boundaries[index])
                for index in range(WINDOW_COUNT)
            ],
            "thresholds": THRESHOLDS,
            "thresholds_frozen_globally": True,
            "thresholds_recalculated_per_window": False,
            "holdout_evaluated": False,
            "statistical_limitation": (
                "Windows are diagnostic subdivisions of the same "
                "validation partition used for early stopping and "
                "threshold selection. They are not independent "
                "test estimates."
            ),
            "metrics": [
                asdict(record)
                for record in records
            ],
        }

        _atomic_write_json(
            output_directory / "temporal_stability_report.json",
            report,
        )

        _atomic_write_csv(
            output_directory / "temporal_stability_metrics.csv",
            [
                asdict(record)
                for record in records
            ],
        )

        _atomic_write_json(
            output_directory / "analysis_manifest.json",
            {
                "analysis_id": output_directory.name,
                "status": "completed",
                "analysis_type": "temporal_threshold_stability",
                "training_execution_id": TRAINING_EXECUTION_ID,
                "evaluation_execution_id": EVALUATION_EXECUTION_ID,
                "source_etl_execution_id": ETL_EXECUTION_ID,
                "validation_rows": VALIDATION_ROWS,
                "window_count": WINDOW_COUNT,
                "thresholds": THRESHOLDS,
                "holdout_evaluated": False,
                "report_path": str(
                    output_directory
                    / "temporal_stability_report.json"
                ),
                "csv_path": str(
                    output_directory
                    / "temporal_stability_metrics.csv"
                ),
            },
        )

        print("\n========== ANALYSIS COMPLETED ==========")
        print(f"Output directory: {output_directory}")

        return output_directory


def main() -> None:
    project_root = Path(__file__).resolve().parents[4]

    analyzer = TemporalThresholdStabilityAnalyzer(
        project_root=project_root,
    )

    analyzer.run()


if __name__ == "__main__":
    main()
