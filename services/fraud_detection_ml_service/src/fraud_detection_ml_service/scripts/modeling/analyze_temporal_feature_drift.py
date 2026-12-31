
from __future__ import annotations

from fraud_detection_ml_service.runs import required_execution_id

import csv
import json
import os
import tempfile
import time
import uuid

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from fraud_detection_ml_service.modeling.feature_contract import (
    IEEE_CIS_FEATURE_CONTRACT,
)
from fraud_detection_ml_service.modeling.feature_drift import (
    FeatureDriftConfig,
    TemporalFeatureDriftAnalyzer,
)


class TemporalFeatureDriftExecutionError(RuntimeError):
    """Raised when feature-drift execution cannot complete safely."""


ETL_EXECUTION_ID = required_execution_id("FRAUD_ETL_EXECUTION_ID")
TRAINING_EXECUTION_ID = required_execution_id("FRAUD_TRAINING_EXECUTION_ID")
EVALUATION_EXECUTION_ID = required_execution_id("FRAUD_EVALUATION_EXECUTION_ID")

TRAINING_CUTOFF = 10_437_996
VALIDATION_CUTOFF = 12_192_842

TRAINING_ROWS = 413_378
VALIDATION_ROWS = 59_054
HOLDOUT_ROWS = 118_108

WINDOW_COUNT = 4
BATCH_SIZE = 1_024


def _quote_identifier(value: str) -> str:
    """Quote a SQL identifier safely."""
    return '"' + value.replace('"', '""') + '"'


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
        raise TemporalFeatureDriftExecutionError(
            "Cannot persist an empty feature-drift CSV."
        )

    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames: list[str] = []
    seen_fields: set[str] = set()

    for record in records:
        for field in record:
            if field not in seen_fields:
                seen_fields.add(field)
                fieldnames.append(field)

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
                fieldnames=fieldnames,
                extrasaction="raise",
            )
            writer.writeheader()
            writer.writerows(records)

            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary_path, path)

    finally:
        temporary_path.unlink(missing_ok=True)


def _csv_safe_record(record: dict[str, Any]) -> dict[str, Any]:
    """Serialize nested result fields without losing their structure."""
    return {
        key: (
            json.dumps(value, sort_keys=True, allow_nan=False)
            if isinstance(value, (dict, list, tuple))
            else value
        )
        for key, value in record.items()
    }


class TemporalFeatureDriftExecution:
    """
    Execute temporal feature-distribution diagnostics.

    Training is the fixed reference population.

    Validation is divided into chronological windows.

    Holdout arrays are deliberately never loaded.
    """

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
            / "lightgbm_baseline_temporal_70_10_20_feature_drift"
        )

        self.numeric_names = (
            IEEE_CIS_FEATURE_CONTRACT.numeric_features
        )
        self.categorical_names = (
            IEEE_CIS_FEATURE_CONTRACT.categorical_features
        )

    @staticmethod
    def _load_json(path: Path) -> dict[str, Any]:
        if not path.is_file():
            raise FileNotFoundError(path)

        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)

        if not isinstance(payload, dict):
            raise TemporalFeatureDriftExecutionError(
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
            raise TemporalFeatureDriftExecutionError(
                "Training execution provenance validation failed."
            )

        if (
            evaluation_manifest.get("execution_id")
            != EVALUATION_EXECUTION_ID
            or evaluation_manifest.get("status") != "completed"
            or evaluation_manifest.get("source_etl_execution_id")
            != ETL_EXECUTION_ID
        ):
            raise TemporalFeatureDriftExecutionError(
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
                raise TemporalFeatureDriftExecutionError(
                    f"Evaluation provenance mismatch: {key}"
                )

        if (
            evaluation_manifest.get("details", {}).get(
                "holdout_evaluated"
            )
            is not False
        ):
            raise TemporalFeatureDriftExecutionError(
                "Holdout evaluation must remain disabled."
            )

        return {
            "training_execution_id": TRAINING_EXECUTION_ID,
            "evaluation_execution_id": EVALUATION_EXECUTION_ID,
            "source_etl_execution_id": ETL_EXECUTION_ID,
            "split_version": "temporal_70_10_20",
            "training_cutoff_transaction_dt": TRAINING_CUTOFF,
            "validation_cutoff_transaction_dt": VALIDATION_CUTOFF,
            "holdout_evaluated": False,
        }

    def _load_feature_arrays(
        self,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """
        Load training and validation arrays only.

        No holdout artifact path is opened or loaded.
        """

        paths = {
            "training_numeric": (
                self.feature_root / "training_numeric.npy"
            ),
            "training_categorical": (
                self.feature_root / "training_categorical.npy"
            ),
            "training_labels": (
                self.feature_root / "training_labels.npy"
            ),
            "validation_numeric": (
                self.feature_root / "validation_numeric.npy"
            ),
            "validation_categorical": (
                self.feature_root / "validation_categorical.npy"
            ),
            "validation_labels": (
                self.feature_root / "validation_labels.npy"
            ),
            "validation_transaction_ids": (
                self.feature_root / "validation_transaction_ids.npy"
            ),
            "vocabulary": (
                self.feature_root / "category_vocabularies.json"
            ),
            "source": self.source_path,
        }

        for name, path in paths.items():
            if not path.is_file():
                raise FileNotFoundError(
                    f"Required {name} artifact is missing: {path}"
                )

        arrays = {
            name: np.load(
                path,
                mmap_mode="r",
                allow_pickle=False,
            )
            for name, path in paths.items()
            if name != "vocabulary" and name != "source"
        }

        expected_shapes = {
            "training_numeric": (
                TRAINING_ROWS,
                len(self.numeric_names),
            ),
            "training_categorical": (
                TRAINING_ROWS,
                len(self.categorical_names),
            ),
            "training_labels": (TRAINING_ROWS,),
            "validation_numeric": (
                VALIDATION_ROWS,
                len(self.numeric_names),
            ),
            "validation_categorical": (
                VALIDATION_ROWS,
                len(self.categorical_names),
            ),
            "validation_labels": (VALIDATION_ROWS,),
            "validation_transaction_ids": (VALIDATION_ROWS,),
        }

        for name, expected_shape in expected_shapes.items():
            if arrays[name].shape != expected_shape:
                raise TemporalFeatureDriftExecutionError(
                    f"{name} shape mismatch: "
                    f"{arrays[name].shape} != {expected_shape}"
                )

        for name in ("training_numeric", "validation_numeric"):
            if arrays[name].dtype.kind != "f":
                raise TemporalFeatureDriftExecutionError(
                    f"{name} must have floating-point dtype."
                )

            if np.isinf(arrays[name]).any():
                raise TemporalFeatureDriftExecutionError(
                    f"{name} contains infinite values."
                )

        for name in ("training_categorical", "validation_categorical"):
            if arrays[name].dtype != np.dtype(np.int32):
                raise TemporalFeatureDriftExecutionError(
                    f"{name} must have int32 dtype."
                )

        for name in ("training_labels", "validation_labels"):
            if arrays[name].dtype != np.dtype(np.uint8):
                raise TemporalFeatureDriftExecutionError(
                    f"{name} must have uint8 dtype."
                )

            if not np.isin(arrays[name], (0, 1)).all():
                raise TemporalFeatureDriftExecutionError(
                    f"{name} contains non-binary labels."
                )

            if np.unique(arrays[name]).size != 2:
                raise TemporalFeatureDriftExecutionError(
                    f"{name} must contain both label classes."
                )

        transaction_ids = arrays["validation_transaction_ids"]

        if transaction_ids.dtype.kind not in "iu":
            raise TemporalFeatureDriftExecutionError(
                "Validation transaction IDs must be integers."
            )

        if np.unique(transaction_ids).size != VALIDATION_ROWS:
            raise TemporalFeatureDriftExecutionError(
                "Validation transaction IDs are not unique."
            )

        vocabularies = self._load_json(paths["vocabulary"])

        if set(vocabularies) != set(self.categorical_names):
            raise TemporalFeatureDriftExecutionError(
                "Vocabulary feature names do not match feature contract."
            )

        for feature_name in self.categorical_names:
            vocabulary = vocabularies[feature_name]

            if not isinstance(vocabulary, dict) or not vocabulary:
                raise TemporalFeatureDriftExecutionError(
                    f"Invalid vocabulary for {feature_name}."
                )

            codes = sorted(vocabulary.values())

            if codes != list(range(len(codes))):
                raise TemporalFeatureDriftExecutionError(
                    f"Non-contiguous category codes for {feature_name}."
                )

            if any(
                not isinstance(category, str)
                or not category
                or category != category.strip()
                for category in vocabulary
            ):
                raise TemporalFeatureDriftExecutionError(
                    f"Invalid category normalization in {feature_name}."
                )

        print("FEATURE ARRAY INTEGRITY: PASS")
        print(f"Training rows: {TRAINING_ROWS:,}")
        print(f"Validation rows: {VALIDATION_ROWS:,}")
        print(f"Numeric features: {len(self.numeric_names)}")
        print(f"Categorical features: {len(self.categorical_names)}")
        print("Holdout arrays loaded: NO")

        return (
            arrays["training_numeric"],
            arrays["training_categorical"],
            arrays["training_labels"],
            arrays["validation_numeric"],
            arrays["validation_categorical"],
            arrays["validation_labels"],
            arrays["validation_transaction_ids"],
        )

    def _load_vocabularies(self) -> dict[str, dict[str, int]]:
        path = self.feature_root / "category_vocabularies.json"
        payload = self._load_json(path)

        return {
            feature_name: {
                str(category): int(code)
                for category, code in payload[feature_name].items()
            }
            for feature_name in self.categorical_names
        }

    def _recover_chronology_and_category_status(
        self,
        transaction_ids: np.ndarray,
        vocabularies: dict[str, dict[str, int]],
    ) ->  tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Recover chronological order and raw categorical missing/unseen
        status from the canonical source Parquet.

        Returned category masks are indexed in original validation-array
        order, not chronological order.
        """

        categorical_count = len(self.categorical_names)

        missing_mask = np.zeros(
            (VALIDATION_ROWS, categorical_count),
            dtype=bool,
        )

        unseen_mask = np.zeros(
            (VALIDATION_ROWS, categorical_count),
            dtype=bool,
        )

        known_categories = [
            set(vocabularies[name])
            for name in self.categorical_names
        ]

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
                connection.execute(
                    "SET preserve_insertion_order = false"
                )

                selected_categories = ",\n".join(
                    f"f.{_quote_identifier(name)}"
                    for name in self.categorical_names
                )

                query = f"""
                    SELECT
                        v.row_index,
                        v.TransactionID,
                        TRY_CAST(f.TransactionDT AS BIGINT)
                            AS transaction_dt,
                        {selected_categories}
                    FROM read_csv(
                        ?,
                        header = true,
                        columns = {{
                            'row_index': 'BIGINT',
                            'TransactionID': 'BIGINT'
                        }}
                    ) AS v
                    INNER JOIN read_parquet(?) AS f
                        ON v.TransactionID =
                           TRY_CAST(f.TransactionID AS BIGINT)
                    ORDER BY
                        TRY_CAST(f.TransactionDT AS BIGINT),
                        TRY_CAST(f.TransactionID AS BIGINT)
                """

                cursor = connection.execute(
                    query,
                    [str(ids_path), str(self.source_path)],
                )

                indices: list[int] = []
                timestamps: list[int] = []
                joined_ids: list[int] = []

                seen = np.zeros(VALIDATION_ROWS, dtype=bool)

                while True:
                    batch = cursor.fetchmany(BATCH_SIZE)

                    if not batch:
                        break

                    for row in batch:
                        row_index = int(row[0])
                        transaction_id = int(row[1])
                        transaction_dt = int(row[2])

                        if not 0 <= row_index < VALIDATION_ROWS:
                            raise TemporalFeatureDriftExecutionError(
                                "Recovered row index is out of range."
                            )

                        if seen[row_index]:
                            raise TemporalFeatureDriftExecutionError(
                                "Duplicate validation row in source join."
                            )

                        seen[row_index] = True

                        indices.append(row_index)
                        joined_ids.append(transaction_id)
                        timestamps.append(transaction_dt)

                        for column_index, raw_value in enumerate(
                            row[3:]
                        ):
                            if raw_value is None:
                                missing_mask[
                                    row_index,
                                    column_index,
                                ] = True
                                continue

                            normalized = str(raw_value).strip()

                            if not normalized:
                                missing_mask[
                                    row_index,
                                    column_index,
                                ] = True
                            elif normalized not in known_categories[
                                column_index
                            ]:
                                unseen_mask[
                                    row_index,
                                    column_index,
                                ] = True

                if len(indices) != VALIDATION_ROWS:
                    raise TemporalFeatureDriftExecutionError(
                        "Source join did not recover all validation rows."
                    )

                if not seen.all():
                    raise TemporalFeatureDriftExecutionError(
                        "Source join omitted validation row indices."
                    )

            finally:
                connection.close()

        chronological_indices = np.asarray(
            indices,
            dtype=np.int64,
        )

        chronological_ids = np.asarray(
            joined_ids,
            dtype=np.int64,
        )

        chronological_timestamps = np.asarray(
            timestamps,
            dtype=np.int64,
        )

        expected_ids = np.asarray(
            transaction_ids,
            dtype=np.int64,
        )[chronological_indices]

        if not np.array_equal(chronological_ids, expected_ids):
            raise TemporalFeatureDriftExecutionError(
                "Source join transaction ID alignment failed."
            )

        if np.any(np.diff(chronological_timestamps) < 0):
            raise TemporalFeatureDriftExecutionError(
                "Recovered timestamps are not chronological."
            )

        if (
            np.any(chronological_timestamps <= TRAINING_CUTOFF)
            or np.any(chronological_timestamps > VALIDATION_CUTOFF)
        ):
            raise TemporalFeatureDriftExecutionError(
                "Recovered rows violate validation temporal boundaries."
            )

        if np.any(missing_mask & unseen_mask):
            raise TemporalFeatureDriftExecutionError(
                "A category cannot be both missing and unseen."
            )

        print("CHRONOLOGICAL ORDER RECOVERY: PASS")
        print(
            f"First timestamp: {int(chronological_timestamps[0])}"
        )
        print(
            f"Last timestamp: {int(chronological_timestamps[-1])}"
        )
        print("RAW CATEGORY STATUS RECOVERY: PASS")

        return (
            chronological_indices,
            chronological_timestamps,
            missing_mask,
            unseen_mask,
        )

    @staticmethod
    def _build_window_ids(
        chronological_indices: np.ndarray,
    ) -> np.ndarray:
        boundaries = np.linspace(
            0,
            VALIDATION_ROWS,
            WINDOW_COUNT + 1,
            dtype=np.int64,
        )

        chronological_window_ids = np.empty(
            VALIDATION_ROWS,
            dtype=np.int8,
        )

        for window_index in range(WINDOW_COUNT):
            start = int(boundaries[window_index])
            end = int(boundaries[window_index + 1])

            chronological_window_ids[start:end] = window_index

        window_ids = np.empty(
            VALIDATION_ROWS,
            dtype=np.int8,
        )

        window_ids[chronological_indices] = chronological_window_ids

        if np.any(
            (window_ids < 0) | (window_ids >= WINDOW_COUNT)
        ):
            raise TemporalFeatureDriftExecutionError(
                "Invalid chronological window assignment."
            )

        return window_ids

    @staticmethod
    def _flatten_results(
        numerical_results: tuple[dict[str, Any], ...],
        categorical_results: tuple[dict[str, Any], ...],
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []

        for feature_type, results in (
            ("numerical", numerical_results),
            ("categorical", categorical_results),
        ):
            for result in results:
                record = {
                    "feature_type": feature_type,
                    **dict(result),
                }
                records.append(_csv_safe_record(record))

        if not records:
            raise TemporalFeatureDriftExecutionError(
                "Feature-drift analyzer returned no results."
            )

        return records

    def run(self) -> Path:
        if not self.project_root.is_dir():
            raise FileNotFoundError(self.project_root)

        started = time.perf_counter()

        provenance = self._validate_provenance()

        (
            training_numeric,
            training_categorical,
            training_labels,
            validation_numeric,
            validation_categorical,
            validation_labels,
            validation_transaction_ids,
        ) = self._load_feature_arrays()

        vocabularies = self._load_vocabularies()

        (
            chronological_indices,
            chronological_timestamps,
            categorical_missing,
            categorical_unseen,
        ) = self._recover_chronology_and_category_status(
            validation_transaction_ids,
            vocabularies,
        )

        window_ids = self._build_window_ids(
            chronological_indices
        )

        print("\n========== FEATURE DRIFT ANALYSIS ==========")
        print("Reference population: training")
        print("Target population: chronological validation windows")
        print(f"Windows: {WINDOW_COUNT}")
        print("Populations: unconditional, fraud, legitimate")

        analyzer = TemporalFeatureDriftAnalyzer(
            config=FeatureDriftConfig(
                window_count=WINDOW_COUNT,
            )
        )

        report = analyzer.analyze(
            training_numeric=training_numeric,
            training_categorical=training_categorical,
            training_labels=training_labels,
            validation_numeric=validation_numeric,
            validation_categorical=validation_categorical,
            validation_labels=validation_labels,
            validation_window_ids=window_ids,
            validation_categorical_missing=categorical_missing,
            validation_categorical_unseen=categorical_unseen,
            numeric_feature_names=self.numeric_names,
            categorical_feature_names=self.categorical_names,
            category_vocabularies=vocabularies,
        )

        report_payload = {
            "analysis_id": uuid.uuid4().hex,
            "analysis_type": "temporal_feature_drift",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "provenance": provenance,
            "reference_population": "training",
            "target_population": "validation",
            "window_count": WINDOW_COUNT,
            "training_rows": TRAINING_ROWS,
            "validation_rows": VALIDATION_ROWS,
            "numeric_feature_count": len(self.numeric_names),
            "categorical_feature_count": len(self.categorical_names),
            "holdout_evaluated": False,
            "configuration": dict(report.configuration),
            "population_counts": dict(report.population_counts),
            "statistical_test_count": report.statistical_test_count,
            "fdr_significant_test_count": (
                report.fdr_significant_test_count
            ),
            "numerical_results": [
                dict(result)
                for result in report.numerical_results
            ],
            "categorical_results": [
                dict(result)
                for result in report.categorical_results
            ],
            "limitations": [
                (
                    "Validation was used for model early stopping and "
                    "threshold selection."
                ),
                (
                    "Temporal windows are subdivisions of the validation "
                    "partition, not independent test populations."
                ),
                (
                    "Feature distribution drift does not independently "
                    "establish concept drift or prove model degradation."
                ),
                (
                    "PSI and Jensen-Shannon divergence quantify distribution "
                    "movement; operational alert thresholds require "
                    "domain-specific calibration."
                ),
                (
                    "KS p-values are sample-size sensitive. Benjamini-"
                    "Hochberg correction controls the specified false "
                    "discovery rate but does not measure practical impact."
                ),
            ],
        }

        csv_records = self._flatten_results(
            report.numerical_results,
            report.categorical_results,
        )

        analysis_id = report_payload["analysis_id"]
        output_directory = self.output_root / analysis_id

        output_directory.mkdir(parents=True, exist_ok=False)

        report_path = (
            output_directory / "temporal_feature_drift_report.json"
        )
        csv_path = (
            output_directory / "temporal_feature_drift_metrics.csv"
        )

        _atomic_write_json(report_path, report_payload)
        _atomic_write_csv(csv_path, csv_records)

        elapsed_seconds = time.perf_counter() - started

        manifest = {
            "analysis_id": analysis_id,
            "analysis_type": "temporal_feature_drift",
            "status": "completed",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "training_execution_id": TRAINING_EXECUTION_ID,
            "evaluation_execution_id": EVALUATION_EXECUTION_ID,
            "source_etl_execution_id": ETL_EXECUTION_ID,
            "split_version": "temporal_70_10_20",
            "training_rows": TRAINING_ROWS,
            "validation_rows": VALIDATION_ROWS,
            "holdout_rows": HOLDOUT_ROWS,
            "numeric_feature_count": len(self.numeric_names),
            "categorical_feature_count": len(self.categorical_names),
            "window_count": WINDOW_COUNT,
            "statistical_test_count": report.statistical_test_count,
            "fdr_significant_test_count": (
                report.fdr_significant_test_count
            ),
            "holdout_evaluated": False,
            "duration_seconds": elapsed_seconds,
            "report_path": str(report_path.resolve()),
            "csv_path": str(csv_path.resolve()),
        }

        _atomic_write_json(
            output_directory / "analysis_manifest.json",
            manifest,
        )

        print("\n========== ANALYSIS COMPLETED ==========")
        print(f"Numerical results: {len(report.numerical_results):,}")
        print(f"Categorical results: {len(report.categorical_results):,}")
        print(
            f"Statistical tests: {report.statistical_test_count:,}"
        )
        print(
            "FDR significant tests: "
            f"{report.fdr_significant_test_count:,}"
        )
        print(f"Duration: {elapsed_seconds:.2f}s")
        print(f"Output directory: {output_directory.resolve()}")
        print("Holdout evaluated: NO")

        return output_directory


def main() -> None:
    project_root = Path(__file__).resolve().parents[4]

    execution = TemporalFeatureDriftExecution(
        project_root=project_root,
    )

    execution.run()


if __name__ == "__main__":
    main()
