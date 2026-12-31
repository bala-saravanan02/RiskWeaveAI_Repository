
from __future__ import annotations

import json
import math
import shutil
import tempfile
import uuid

from pathlib import Path
from typing import Any, Final

import duckdb
import numpy as np

from fraud_detection_ml_service.eda.models import EDAInputArtifacts
from fraud_detection_ml_service.modeling.feature_contract import (
    IEEE_CIS_FEATURE_CONTRACT,
    FeatureContractError,
)
from fraud_detection_ml_service.modeling.models import (
    FeatureExtractionArtifacts,
    FeatureExtractionConfig,
    FeaturePartitionArtifacts,
    TemporalSplitReport,
)


class FeatureExtractionError(RuntimeError):
    """Raised when model feature extraction fails."""


class TemporalFeatureExtractor:
    """Extract deterministic, temporally partitioned model features."""

    _TRANSACTION_ID: Final[str] = "TransactionID"
    _TIMESTAMP: Final[str] = "TransactionDT"
    _LABEL: Final[str] = "isFraud"

    def extract(
        self,
        artifacts: EDAInputArtifacts,
        config: FeatureExtractionConfig,
        split_report: TemporalSplitReport,
    ) -> FeatureExtractionArtifacts:
        """Extract training and validation arrays using training-only vocabularies."""

        self._validate_inputs(artifacts, config, split_report)

        output_directory = config.output_directory
        output_directory.parent.mkdir(parents=True, exist_ok=True)

        if output_directory.exists() and not config.overwrite:
            raise FeatureExtractionError(
                f"Output directory already exists: {output_directory}"
            )

        staging_directory = Path(
            tempfile.mkdtemp(
                prefix=f".{output_directory.name}.staging-",
                dir=output_directory.parent,
            )
        )

        try:
            with duckdb.connect(":memory:") as connection:
                connection.execute(
                    f"SET memory_limit = '{config.memory_limit}'"
                )
                connection.execute(
                    f"SET threads = {config.threads}"
                )
                connection.execute(
                    "SET preserve_insertion_order = false"
                )

                self._validate_feature_schema(
                    connection,
                    artifacts,
                )

                vocabularies = self._build_training_vocabularies(
                    connection,
                    artifacts,
                    split_report.training_cutoff_transaction_dt,
                )

                vocabulary_path = (
                    staging_directory / "category_vocabularies.json"
                )

                self._write_vocabularies(
                    vocabulary_path,
                    vocabularies,
                )

                split_report_path = (
                    staging_directory / "temporal_split_report.json"
                )
                split_report_payload = {
                    "dataset_id": split_report.dataset_id,
                    "source_etl_execution_id": (
                        split_report.source_etl_execution_id
                    ),
                    "training_cutoff_transaction_dt": (
                        split_report.training_cutoff_transaction_dt
                    ),
                    "validation_cutoff_transaction_dt": (
                        split_report.validation_cutoff_transaction_dt
                    ),
                    "partitions": {
                        "training": {
                            "row_count": split_report.training.row_count,
                        },
                        "validation": {
                            "row_count": split_report.validation.row_count,
                        },
                        "holdout": {
                            "row_count": split_report.holdout.row_count,
                        },
                    },
                }
                split_report_path.write_text(
                    json.dumps(
                        split_report_payload,
                        indent=2,
                        sort_keys=True,
                    ) + "\n",
                    encoding="utf-8",
                )

                training = self._extract_partition(
                    connection=connection,
                    artifacts=artifacts,
                    output_directory=staging_directory,
                    partition_name="training",
                    predicate=(
                        "TRY_CAST(f.TransactionDT AS BIGINT) <= ?"
                    ),
                    predicate_parameters=(
                        split_report.training_cutoff_transaction_dt,
                    ),
                    expected_rows=split_report.training.row_count,
                    vocabularies=vocabularies,
                    batch_size=config.batch_size,
                )

                validation = self._extract_partition(
                    connection=connection,
                    artifacts=artifacts,
                    output_directory=staging_directory,
                    partition_name="validation",
                    predicate=(
                        "TRY_CAST(f.TransactionDT AS BIGINT) > ? "
                        "AND TRY_CAST(f.TransactionDT AS BIGINT) <= ?"
                    ),
                    predicate_parameters=(
                        split_report.training_cutoff_transaction_dt,
                        split_report.validation_cutoff_transaction_dt,
                    ),
                    expected_rows=split_report.validation.row_count,
                    vocabularies=vocabularies,
                    batch_size=config.batch_size,
                )

                holdout = self._extract_partition(
                    connection=connection,
                    artifacts=artifacts,
                    output_directory=staging_directory,
                    partition_name="holdout",
                    predicate=(
                        "TRY_CAST(f.TransactionDT AS BIGINT) > ?"
                    ),
                    predicate_parameters=(
                        split_report.validation_cutoff_transaction_dt,
                    ),
                    expected_rows=split_report.holdout.row_count,
                    vocabularies=vocabularies,
                    batch_size=config.batch_size,
                    )

                partition_checks = (
                    (
                        training,
                        split_report.training,
                        "TRY_CAST(f.TransactionDT AS BIGINT) <= ?",
                        (split_report.training_cutoff_transaction_dt,),
                    ),
                    (
                        validation,
                        split_report.validation,
                        (
                            "TRY_CAST(f.TransactionDT AS BIGINT) > ? "
                            "AND TRY_CAST(f.TransactionDT AS BIGINT) <= ?"
                        ),
                        (
                            split_report.training_cutoff_transaction_dt,
                            split_report.validation_cutoff_transaction_dt,
                        ),
                    ),
                    (
                        holdout,
                        split_report.holdout,
                        "TRY_CAST(f.TransactionDT AS BIGINT) > ?",
                        (split_report.validation_cutoff_transaction_dt,),
                    ),
                )

                for (
                    partition,
                    expected_metrics,
                    predicate,
                    predicate_parameters,
                ) in partition_checks:
                    self._validate_extracted_partition(
                        connection=connection,
                        artifacts=artifacts,
                        partition=partition,
                        expected_metrics=expected_metrics,
                        predicate=predicate,
                        predicate_parameters=predicate_parameters,
                        vocabularies=vocabularies,
                        batch_size=config.batch_size,
                    )

            # Publish the complete artifact directory atomically.
            # Do not construct returned artifact paths before this step.
            self._commit_output_directory(
                staging_directory,
                output_directory,
                overwrite=config.overwrite,
            )

            def published_partition(
                partition: FeaturePartitionArtifacts,
            ) -> FeaturePartitionArtifacts:
                """Rebase staging paths onto the published directory."""

                return FeaturePartitionArtifacts(
                    numeric_features_path=(
                        output_directory
                        / partition.numeric_features_path.name
                    ),
                    categorical_features_path=(
                        output_directory
                        / partition.categorical_features_path.name
                    ),
                    labels_path=(
                        output_directory
                        / partition.labels_path.name
                    ),
                    transaction_ids_path=(
                        output_directory
                        / partition.transaction_ids_path.name
                    ),
                    row_count=partition.row_count,
                    numeric_feature_count=(
                        partition.numeric_feature_count
                    ),
                    categorical_feature_count=(
                        partition.categorical_feature_count
                    ),
                )

            return FeatureExtractionArtifacts(
                training=published_partition(training),
                validation=published_partition(validation),
                holdout=published_partition(holdout),
                category_vocabulary_path=(
                    output_directory / "category_vocabularies.json"
                ),
                numeric_feature_names=(
                    IEEE_CIS_FEATURE_CONTRACT.numeric_features
                ),
                categorical_feature_names=(
                    IEEE_CIS_FEATURE_CONTRACT.categorical_features
                ),
                source_etl_execution_id=(
                    split_report.source_etl_execution_id
                ),
                training_cutoff_transaction_dt=(
                    split_report.training_cutoff_transaction_dt
                ),
                validation_cutoff_transaction_dt=(
                    split_report.validation_cutoff_transaction_dt
                ),
            )

        except FeatureExtractionError:
            raise

        except (
            duckdb.Error,
            OSError,
            ValueError,
            TypeError,
            OverflowError,
        ) as exc:
            raise FeatureExtractionError(
                f"Feature extraction failed: {exc}"
            ) from exc

        finally:
            if staging_directory.exists():
                shutil.rmtree(
                    staging_directory,
                    ignore_errors=True,
                )

    def _validate_inputs(
    self,
    artifacts: EDAInputArtifacts,
    config: FeatureExtractionConfig,
    split_report: TemporalSplitReport,
) -> None:
        if not isinstance(artifacts, EDAInputArtifacts):
            raise TypeError("artifacts must be EDAInputArtifacts.")

        if not isinstance(config, FeatureExtractionConfig):
            raise TypeError("config must be FeatureExtractionConfig.")

        if not isinstance(split_report, TemporalSplitReport):
            raise TypeError("split_report must be TemporalSplitReport.")

        if (
            split_report.training_cutoff_transaction_dt
            >= split_report.validation_cutoff_transaction_dt
        ):
            raise FeatureExtractionError("Invalid temporal cutoffs.")

        if (
            split_report.feature_count
            != IEEE_CIS_FEATURE_CONTRACT.feature_count
        ):
            raise FeatureExtractionError(
                "Temporal split feature count does not match "
                "the canonical feature contract."
            )

        if (
            split_report.total_row_count
            != artifacts.train_features.row_count
            or split_report.total_row_count
            != artifacts.train_labels.row_count
        ):
            raise FeatureExtractionError(
                "Temporal split row count does not match source artifacts."
            )

        expected_partition_rows = (
            split_report.training.row_count
            + split_report.validation.row_count
            + split_report.holdout.row_count
        )

        if expected_partition_rows != split_report.total_row_count:
            raise FeatureExtractionError(
                "Three-way partition counts do not reconcile."
            )

        if not split_report.source_etl_execution_id.strip():
            raise FeatureExtractionError(
                "Source ETL execution ID cannot be empty."
            )

        for artifact in (
            artifacts.train_features,
            artifacts.train_labels,
        ):
            if not artifact.path.is_file():
                raise FeatureExtractionError(
                    f"Source artifact does not exist: {artifact.path}"
                )

    def _validate_feature_schema(
        self,
        connection: duckdb.DuckDBPyConnection,
        artifacts: EDAInputArtifacts,
    ) -> None:
        rows = connection.execute(
            "DESCRIBE SELECT * FROM read_parquet(?)",
            [artifacts.train_features.path.as_posix()],
        ).fetchall()

        source_columns = tuple(
            str(row[0]) for row in rows
        )

        try:
            IEEE_CIS_FEATURE_CONTRACT.validate_source_columns(
                source_columns
            )
        except FeatureContractError as exc:
            raise FeatureExtractionError(
                f"Feature source schema validation failed: {exc}"
            ) from exc

    def _build_training_vocabularies(
    self,
    connection: duckdb.DuckDBPyConnection,
    artifacts: EDAInputArtifacts,
    training_cutoff: int,
) -> dict[str, dict[str, int]]:
        """Build deterministic category mappings using training rows only."""

        feature_path = artifacts.train_features.path.as_posix()
        vocabularies: dict[str, dict[str, int]] = {}

        for column in (
            IEEE_CIS_FEATURE_CONTRACT.categorical_features
        ):
            quoted = self._quote_identifier(column)

            rows = connection.execute(
                f"""
                SELECT DISTINCT
                    TRIM(CAST({quoted} AS VARCHAR)) AS category_value
                FROM read_parquet(?)
                WHERE TRY_CAST(TransactionDT AS DOUBLE) <= ?
                  AND NULLIF(
                      TRIM(CAST({quoted} AS VARCHAR)),
                      ''
                  ) IS NOT NULL
                ORDER BY category_value
                """,
                [feature_path, training_cutoff],
            ).fetchall()

            values = [
                str(row[0])
                for row in rows
            ]

            vocabularies[column] = {
                value: index
                for index, value in enumerate(values)
            }

        return vocabularies

    @staticmethod
    def _write_vocabularies(
        path: Path,
        vocabularies: dict[str, dict[str, int]],
    ) -> None:
        temporary_path = path.with_suffix(".tmp")

        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                vocabularies,
                file,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            file.flush()

        temporary_path.replace(path)


    def _extract_partition(
    self,
    connection: duckdb.DuckDBPyConnection,
    artifacts: EDAInputArtifacts,
    output_directory: Path,
    partition_name: str,
    predicate: str,
    predicate_parameters: tuple[int, ...],
    expected_rows: int,
    vocabularies: dict[str, dict[str, int]],
    batch_size: int,
) -> FeaturePartitionArtifacts:

        numeric_names = IEEE_CIS_FEATURE_CONTRACT.numeric_features
        categorical_names = IEEE_CIS_FEATURE_CONTRACT.categorical_features

        feature_path = artifacts.train_features.path.as_posix()
        label_path = artifacts.train_labels.path.as_posix()

        count = connection.execute(
            f"""
            SELECT COUNT(*)
            FROM read_parquet(?) f
            INNER JOIN read_parquet(?) l
                ON TRY_CAST(f.TransactionID AS BIGINT)
                = TRY_CAST(l.TransactionID AS BIGINT)
            WHERE {predicate}
            """,
            [
                feature_path,
                label_path,
                *predicate_parameters,
            ],
        ).fetchone()[0]

        if count != expected_rows:
            raise FeatureExtractionError(
                f"{partition_name} row count mismatch: "
                f"expected={expected_rows}, actual={count}."
            )

        if count <= 0:
            raise FeatureExtractionError(
                f"{partition_name} partition is empty."
            )

        numeric_path = output_directory / f"{partition_name}_numeric.npy"
        categorical_path = output_directory / f"{partition_name}_categorical.npy"
        labels_path = output_directory / f"{partition_name}_labels.npy"
        transaction_ids_path = (
            output_directory / f"{partition_name}_transaction_ids.npy"
        )

        numeric_array = np.lib.format.open_memmap(
            numeric_path,
            mode="w+",
            dtype=np.float32,
            shape=(count, len(numeric_names)),
        )

        categorical_array = np.lib.format.open_memmap(
            categorical_path,
            mode="w+",
            dtype=np.int32,
            shape=(count, len(categorical_names)),
        )

        labels_array = np.lib.format.open_memmap(
            labels_path,
            mode="w+",
            dtype=np.uint8,
            shape=(count,),
        )

        ids_array = np.lib.format.open_memmap(
            transaction_ids_path,
            mode="w+",
            dtype=np.int64,
            shape=(count,),
        )

        numeric_projection = ", ".join(
            f"CAST(f.{self._quote_identifier(name)} AS VARCHAR)"
            for name in numeric_names
        )

        categorical_projection = ", ".join(
            f"CAST(f.{self._quote_identifier(name)} AS VARCHAR)"
            for name in categorical_names
        )

        # Deliberately no global ORDER BY.
        query = f"""
            SELECT
                TRY_CAST(f.TransactionID AS BIGINT),
                TRY_CAST(l.isFraud AS INTEGER),
                {numeric_projection},
                {categorical_projection}
            FROM read_parquet(?) f
            INNER JOIN read_parquet(?) l
                ON TRY_CAST(f.TransactionID AS BIGINT)
                = TRY_CAST(l.TransactionID AS BIGINT)
            WHERE {predicate}
        """

        written = 0

        try:
            cursor = connection.execute(
                query,
                [
                    feature_path,
                    label_path,
                    *predicate_parameters,
                ],
            )

            while True:
                rows = cursor.fetchmany(batch_size)

                if not rows:
                    break

                batch_count = len(rows)

                if written + batch_count > count:
                    raise FeatureExtractionError(
                        f"{partition_name} produced more rows than expected."
                    )

                batch_numeric = np.empty(
                    (batch_count, len(numeric_names)),
                    dtype=np.float32,
                )

                batch_categorical = np.full(
                    (batch_count, len(categorical_names)),
                    -1,
                    dtype=np.int32,
                )

                batch_labels = np.empty(
                    batch_count,
                    dtype=np.uint8,
                )

                batch_ids = np.empty(
                    batch_count,
                    dtype=np.int64,
                )

                for row_index, row in enumerate(rows):
                    transaction_id = row[0]
                    label = row[1]

                    if (
                        transaction_id is None
                        or isinstance(label, bool)
                        or label not in (0, 1)
                    ):
                        raise FeatureExtractionError(
                            f"Invalid identity or label in {partition_name}."
                        )

                    batch_ids[row_index] = transaction_id
                    batch_labels[row_index] = label

                    for feature_index, column in enumerate(numeric_names):
                        raw_value = row[2 + feature_index]

                        batch_numeric[row_index, feature_index] = (
                            self._parse_numeric(
                                raw_value,
                                column,
                                transaction_id,
                            )
                        )

                    category_offset = 2 + len(numeric_names)

                    for feature_index, column in enumerate(categorical_names):
                        raw_value = row[category_offset + feature_index]

                        batch_categorical[row_index, feature_index] = (
                            self._encode_category(
                                raw_value,
                                vocabularies[column],
                            )
                        )

                end = written + batch_count

                numeric_array[written:end] = batch_numeric
                categorical_array[written:end] = batch_categorical
                labels_array[written:end] = batch_labels
                ids_array[written:end] = batch_ids

                written = end

            if written != expected_rows:
                raise FeatureExtractionError(
                    f"{partition_name} extraction incomplete: "
                    f"expected={expected_rows}, written={written}."
                )

            for array in (
                numeric_array,
                categorical_array,
                labels_array,
                ids_array,
            ):
                array.flush()

        finally:
            del numeric_array
            del categorical_array
            del labels_array
            del ids_array

        return FeaturePartitionArtifacts(
            numeric_features_path=numeric_path,
            categorical_features_path=categorical_path,
            labels_path=labels_path,
            transaction_ids_path=transaction_ids_path,
            row_count=count,
            numeric_feature_count=len(numeric_names),
            categorical_feature_count=len(categorical_names),
        )

    def _validate_extracted_partition(
        self,
        connection: duckdb.DuckDBPyConnection,
        artifacts: EDAInputArtifacts,
        partition: FeaturePartitionArtifacts,
        expected_metrics: Any,
        predicate: str,
        predicate_parameters: tuple[int, ...],
        vocabularies: dict[str, dict[str, int]],
        batch_size: int,
    ) -> None:
        """Verify extracted arrays against their exact source partition."""

        expected_rows = expected_metrics.row_count
        expected_fraud = expected_metrics.fraud_count

        if partition.row_count != expected_rows:
            raise FeatureExtractionError(
                f"{partition.numeric_features_path.stem}: "
                "partition row count mismatch."
            )

        numeric = np.load(
            partition.numeric_features_path,
            mmap_mode="r",
            allow_pickle=False,
        )
        categorical = np.load(
            partition.categorical_features_path,
            mmap_mode="r",
            allow_pickle=False,
        )
        labels = np.load(
            partition.labels_path,
            mmap_mode="r",
            allow_pickle=False,
        )
        transaction_ids = np.load(
            partition.transaction_ids_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        numeric_count = len(
            IEEE_CIS_FEATURE_CONTRACT.numeric_features
        )
        categorical_names = (
            IEEE_CIS_FEATURE_CONTRACT.categorical_features
        )

        expected_shapes = (
            (numeric, (expected_rows, numeric_count), np.dtype("float32")),
            (
                categorical,
                (expected_rows, len(categorical_names)),
                np.dtype("int32"),
            ),
            (labels, (expected_rows,), np.dtype("uint8")),
            (transaction_ids, (expected_rows,), np.dtype("int64")),
        )

        for array, expected_shape, expected_dtype in expected_shapes:
            if array.shape != expected_shape:
                raise FeatureExtractionError(
                    f"Invalid array shape in {partition.row_count}-row "
                    f"partition: expected={expected_shape}, "
                    f"actual={array.shape}."
                )

            if array.dtype != expected_dtype:
                raise FeatureExtractionError(
                    f"Invalid array dtype: expected={expected_dtype}, "
                    f"actual={array.dtype}."
                )

        # Validate numeric and categorical values in bounded batches.
        # NaN is allowed for missing numeric observations; infinity is not.
        for start in range(0, expected_rows, batch_size):
            end = min(start + batch_size, expected_rows)

            if np.isinf(numeric[start:end]).any():
                raise FeatureExtractionError(
                    "Infinite numeric value detected in extracted "
                    f"partition: {partition.numeric_features_path.name}."
                )

            category_batch = categorical[start:end]

            for index, column in enumerate(categorical_names):
                values = category_batch[:, index]
                vocabulary_size = len(vocabularies[column])

                if (
                    np.any(values < -1)
                    or np.any(values >= vocabulary_size)
                ):
                    raise FeatureExtractionError(
                        f"Invalid categorical encoding in column={column!r}."
                    )

        if np.any(labels > 1):
            raise FeatureExtractionError(
                "Extracted labels contain values outside the binary domain."
            )

        extracted_fraud = int(np.count_nonzero(labels))

        if extracted_fraud != expected_fraud:
            raise FeatureExtractionError(
                f"Fraud count mismatch: expected={expected_fraud}, "
                f"actual={extracted_fraud}."
            )

        # Read only identity and label columns from the source.
        # No full feature matrix is materialized.
        source_ids = np.empty(expected_rows, dtype=np.int64)
        source_labels = np.empty(expected_rows, dtype=np.uint8)

        cursor = connection.execute(
            f"""
            SELECT
                TRY_CAST(f.TransactionID AS BIGINT),
                TRY_CAST(l.isFraud AS INTEGER)
            FROM read_parquet(?) f
            INNER JOIN read_parquet(?) l
                ON TRY_CAST(f.TransactionID AS BIGINT)
                 = TRY_CAST(l.TransactionID AS BIGINT)
            WHERE {predicate}
            """,
            [
                artifacts.train_features.path.as_posix(),
                artifacts.train_labels.path.as_posix(),
                *predicate_parameters,
            ],
        )

        source_written = 0

        while True:
            rows = cursor.fetchmany(batch_size)

            if not rows:
                break

            batch_count = len(rows)
            end = source_written + batch_count

            if end > expected_rows:
                raise FeatureExtractionError(
                    "Source partition produced more rows than expected."
                )

            for index, (transaction_id, label) in enumerate(rows):
                if (
                    transaction_id is None
                    or label is None
                    or isinstance(label, bool)
                    or label not in (0, 1)
                ):
                    raise FeatureExtractionError(
                        "Invalid source identity or label during "
                        "partition verification."
                    )

                source_ids[source_written + index] = transaction_id
                source_labels[source_written + index] = label

            source_written = end

        if source_written != expected_rows:
            raise FeatureExtractionError(
                f"Source verification row mismatch: "
                f"expected={expected_rows}, actual={source_written}."
            )

        if int(np.count_nonzero(source_labels)) != expected_fraud:
            raise FeatureExtractionError(
                "Source fraud count differs from temporal split report."
            )

        # Compare identities in sorted order. Sorting both sides separately
        # removes dependence on DuckDB's physical row-return order.
        source_order = np.argsort(source_ids, kind="stable")
        extracted_order = np.argsort(
            transaction_ids,
            kind="stable",
        )

        sorted_source_ids = source_ids[source_order]
        sorted_extracted_ids = transaction_ids[extracted_order]

        if np.any(np.diff(sorted_source_ids) == 0):
            raise FeatureExtractionError(
                "Duplicate transaction IDs detected in source partition."
            )

        if np.any(np.diff(sorted_extracted_ids) == 0):
            raise FeatureExtractionError(
                "Duplicate transaction IDs detected in extracted partition."
            )

        if not np.array_equal(
            sorted_source_ids,
            sorted_extracted_ids,
        ):
            raise FeatureExtractionError(
                "Extracted transaction IDs do not exactly match "
                "the expected temporal source partition."
            )

        # Compare labels after aligning by transaction ID.
        if not np.array_equal(
            source_labels[source_order],
            labels[extracted_order],
        ):
            raise FeatureExtractionError(
                "Extracted labels do not match their source "
                "transaction IDs."
            )

    @staticmethod
    def _parse_numeric(
        raw_value: Any,
        column: str,
        transaction_id: int,
    ) -> np.float32:
        if raw_value is None:
            return np.float32(np.nan)

        text_value = str(raw_value).strip()

        if not text_value:
            return np.float32(np.nan)

        try:
            value = float(text_value)
        except (
            ValueError,
            TypeError,
            OverflowError,
        ) as exc:
            raise FeatureExtractionError(
                f"Numeric conversion failed for column={column!r}, "
                f"TransactionID={transaction_id}, "
                f"value={text_value!r}."
            ) from exc

        if not math.isfinite(value):
            raise FeatureExtractionError(
                f"Non-finite numeric value in column={column!r}, "
                f"TransactionID={transaction_id}."
            )

        if abs(value) > np.finfo(np.float32).max:
            raise FeatureExtractionError(
                f"float32 overflow in column={column!r}, "
                f"TransactionID={transaction_id}."
            )

        result = np.float32(value)

        if not np.isfinite(result):
            raise FeatureExtractionError(
                f"float32 conversion produced a non-finite value "
                f"in column={column!r}, TransactionID={transaction_id}."
            )

        return result

    @staticmethod
    def _encode_category(
        raw_value: Any,
        vocabulary: dict[str, int],
    ) -> int:
        if raw_value is None:
            return -1

        value = str(raw_value).strip()

        if not value:
            return -1

        return vocabulary.get(value, -1)

    @staticmethod
    def _quote_identifier(identifier: str) -> str:
        return '"' + identifier.replace('"', '""') + '"'

    @staticmethod
    def _commit_output_directory(
        staging_directory: Path,
        output_directory: Path,
        overwrite: bool,
    ) -> None:
        if not output_directory.exists():
            staging_directory.replace(output_directory)
            return

        if not overwrite:
            raise FeatureExtractionError(
                f"Output directory already exists: {output_directory}"
            )

        backup_directory = output_directory.with_name(
            f".{output_directory.name}.backup-{uuid.uuid4().hex}"
        )

        output_directory.replace(backup_directory)

        try:
            staging_directory.replace(output_directory)
        except OSError:
            backup_directory.replace(output_directory)
            raise

        shutil.rmtree(backup_directory)
