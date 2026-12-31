
from __future__ import annotations

from typing import Final

import duckdb

from fraud_detection_ml_service.eda.models import EDAInputArtifacts
from fraud_detection_ml_service.modeling.models import (
    TemporalPartitionMetrics,
    TemporalSplitConfig,
    TemporalSplitReport,
)


class TemporalSplitError(RuntimeError):
    """Raised when chronological partitioning or integrity validation fails."""


class TemporalSplitValidator:
    """Validate and report a reproducible three-way chronological split."""

    _FEATURE_ID: Final[str] = "TransactionID"
    _TIMESTAMP: Final[str] = "TransactionDT"
    _LABEL_ID: Final[str] = "TransactionID"
    _LABEL: Final[str] = "isFraud"

    def validate(
        self,
        artifacts: EDAInputArtifacts,
        config: TemporalSplitConfig,
    ) -> TemporalSplitReport:
        """Validate source integrity and calculate three partition metrics."""

        if not isinstance(artifacts, EDAInputArtifacts):
            raise TypeError("artifacts must be EDAInputArtifacts.")

        if not isinstance(config, TemporalSplitConfig):
            raise TypeError("config must be TemporalSplitConfig.")

        self._validate_artifact_metadata(artifacts)

        try:
            with duckdb.connect(":memory:") as connection:
                connection.execute(
                    f"SET memory_limit = '{config.memory_limit}'"
                )
                connection.execute(f"SET threads = {config.threads}")
                connection.execute("SET preserve_insertion_order = false")

                self._validate_schema(connection, artifacts)
                self._validate_source_integrity(connection, artifacts)
                self._validate_identity_alignment(connection, artifacts)

                training, validation, holdout = (
                    self._calculate_partition_metrics(
                        connection=connection,
                        artifacts=artifacts,
                        training_cutoff=config.training_cutoff_transaction_dt,
                        validation_cutoff=config.validation_cutoff_transaction_dt,
                    )
                )

                return TemporalSplitReport(
                    dataset_id=config.dataset_id,
                    source_etl_execution_id=config.source_etl_execution_id,
                    training_cutoff_transaction_dt=(
                        config.training_cutoff_transaction_dt
                    ),
                    validation_cutoff_transaction_dt=(
                        config.validation_cutoff_transaction_dt
                    ),
                    training=training,
                    validation=validation,
                    holdout=holdout,
                    total_row_count=(
                        training.row_count
                        + validation.row_count
                        + holdout.row_count
                    ),
                    feature_count=artifacts.train_features.column_count - 2,
                )

        except TemporalSplitError:
            raise

        except duckdb.Error as exc:
            raise TemporalSplitError(
                f"DuckDB temporal split validation failed: {exc}"
            ) from exc

    @staticmethod
    def _validate_artifact_metadata(
        artifacts: EDAInputArtifacts,
    ) -> None:
        for artifact in (
            artifacts.train_features,
            artifacts.train_labels,
        ):
            if not artifact.path.is_file():
                raise TemporalSplitError(
                    f"Required artifact does not exist: {artifact.path}"
                )

            if artifact.format.lower() != "parquet":
                raise TemporalSplitError(
                    f"Unsupported artifact format: {artifact.format}"
                )

        if (
            artifacts.train_features.row_count
            != artifacts.train_labels.row_count
        ):
            raise TemporalSplitError(
                "Feature and label artifact row counts differ."
            )

        if artifacts.train_features.column_count < 3:
            raise TemporalSplitError(
                "Feature artifact must contain TransactionID, "
                "TransactionDT, and at least one model feature."
            )

        if artifacts.train_labels.column_count != 2:
            raise TemporalSplitError(
                "Label artifact must contain exactly two columns."
            )

    def _validate_schema(
        self,
        connection: duckdb.DuckDBPyConnection,
        artifacts: EDAInputArtifacts,
    ) -> None:
        feature_schema = self._read_schema(
            connection,
            artifacts.train_features.path.as_posix(),
        )

        label_schema = self._read_schema(
            connection,
            artifacts.train_labels.path.as_posix(),
        )

        required_features = {
            self._FEATURE_ID,
            self._TIMESTAMP,
        }
        required_labels = {
            self._LABEL_ID,
            self._LABEL,
        }

        missing_features = required_features - feature_schema
        missing_labels = required_labels - label_schema

        if missing_features:
            raise TemporalSplitError(
                f"Missing required feature columns: "
                f"{sorted(missing_features)}"
            )

        if missing_labels:
            raise TemporalSplitError(
                f"Missing required label columns: "
                f"{sorted(missing_labels)}"
            )

        if len(feature_schema) != artifacts.train_features.column_count:
            raise TemporalSplitError(
                "Feature artifact column count does not match metadata."
            )

        if len(label_schema) != artifacts.train_labels.column_count:
            raise TemporalSplitError(
                "Label artifact column count does not match metadata."
            )

    @staticmethod
    def _read_schema(
        connection: duckdb.DuckDBPyConnection,
        path: str,
    ) -> set[str]:
        rows = connection.execute(
            "DESCRIBE SELECT * FROM read_parquet(?)",
            [path],
        ).fetchall()

        return {str(row[0]) for row in rows}

    def _validate_source_integrity(
        self,
        connection: duckdb.DuckDBPyConnection,
        artifacts: EDAInputArtifacts,
    ) -> None:
        feature_path = artifacts.train_features.path.as_posix()
        label_path = artifacts.train_labels.path.as_posix()

        feature_quality = connection.execute(
            """
            SELECT
                COUNT(*) AS row_count,

                COUNT(*) FILTER (
                    WHERE TRY_CAST(TransactionID AS BIGINT) IS NULL
                ) AS invalid_ids,

                COUNT(DISTINCT TRY_CAST(TransactionID AS BIGINT))
                    AS distinct_ids,

                COUNT(*) FILTER (
                    WHERE TRY_CAST(TransactionDT AS DOUBLE) IS NULL
                       OR NOT ISFINITE(
                           TRY_CAST(TransactionDT AS DOUBLE)
                       )
                       OR TRY_CAST(TransactionDT AS DOUBLE)
                          != TRUNC(
                              TRY_CAST(TransactionDT AS DOUBLE)
                          )
                ) AS invalid_timestamps

            FROM read_parquet(?)
            """,
            [feature_path],
        ).fetchone()

        label_quality = connection.execute(
            """
            SELECT
                COUNT(*) AS row_count,

                COUNT(*) FILTER (
                    WHERE TRY_CAST(TransactionID AS BIGINT) IS NULL
                ) AS invalid_ids,

                COUNT(DISTINCT TRY_CAST(TransactionID AS BIGINT))
                    AS distinct_ids,

                COUNT(*) FILTER (
                    WHERE TRY_CAST(isFraud AS INTEGER) IS NULL
                       OR TRY_CAST(isFraud AS INTEGER) NOT IN (0, 1)
                ) AS invalid_labels

            FROM read_parquet(?)
            """,
            [label_path],
        ).fetchone()

        if feature_quality[0] != artifacts.train_features.row_count:
            raise TemporalSplitError(
                "Feature artifact row count differs from metadata."
            )

        if label_quality[0] != artifacts.train_labels.row_count:
            raise TemporalSplitError(
                "Label artifact row count differs from metadata."
            )

        if feature_quality[1] != 0:
            raise TemporalSplitError(
                f"Feature artifact contains {feature_quality[1]} invalid IDs."
            )

        if label_quality[1] != 0:
            raise TemporalSplitError(
                f"Label artifact contains {label_quality[1]} invalid IDs."
            )

        if feature_quality[2] != feature_quality[0]:
            raise TemporalSplitError(
                "Feature artifact contains duplicate transaction IDs."
            )

        if label_quality[2] != label_quality[0]:
            raise TemporalSplitError(
                "Label artifact contains duplicate transaction IDs."
            )

        if feature_quality[3] != 0:
            raise TemporalSplitError(
                "Feature artifact contains invalid or non-integer timestamps."
            )

        if label_quality[3] != 0:
            raise TemporalSplitError(
                f"Label artifact contains {label_quality[3]} invalid labels."
            )

    def _validate_identity_alignment(
        self,
        connection: duckdb.DuckDBPyConnection,
        artifacts: EDAInputArtifacts,
    ) -> None:
        feature_path = artifacts.train_features.path.as_posix()
        label_path = artifacts.train_labels.path.as_posix()

        unmatched = connection.execute(
            """
            WITH features AS (
                SELECT TRY_CAST(TransactionID AS BIGINT) AS transaction_id
                FROM read_parquet(?)
            ),
            labels AS (
                SELECT TRY_CAST(TransactionID AS BIGINT) AS transaction_id
                FROM read_parquet(?)
            )
            SELECT
                (
                    SELECT COUNT(*)
                    FROM features f
                    ANTI JOIN labels l USING (transaction_id)
                ) AS unmatched_features,

                (
                    SELECT COUNT(*)
                    FROM labels l
                    ANTI JOIN features f USING (transaction_id)
                ) AS unmatched_labels
            """,
            [feature_path, label_path],
        ).fetchone()

        if unmatched[0] != 0 or unmatched[1] != 0:
            raise TemporalSplitError(
                "Feature/label transaction identity mismatch: "
                f"unmatched_features={unmatched[0]}, "
                f"unmatched_labels={unmatched[1]}."
            )

    def _calculate_partition_metrics(
        self,
        connection: duckdb.DuckDBPyConnection,
        artifacts: EDAInputArtifacts,
        training_cutoff: int,
        validation_cutoff: int,
    ) -> tuple[
        TemporalPartitionMetrics,
        TemporalPartitionMetrics,
        TemporalPartitionMetrics,
    ]:
        rows = connection.execute(
            """
            WITH joined AS (
                SELECT
                    TRY_CAST(f.TransactionID AS BIGINT)
                        AS transaction_id,

                    TRY_CAST(f.TransactionDT AS BIGINT)
                        AS transaction_dt,

                    TRY_CAST(l.isFraud AS INTEGER)
                        AS is_fraud

                FROM read_parquet(?) f

                INNER JOIN read_parquet(?) l
                    ON TRY_CAST(f.TransactionID AS BIGINT)
                     = TRY_CAST(l.TransactionID AS BIGINT)
            ),

            partitioned AS (
                SELECT
                    *,
                    CASE
                        WHEN transaction_dt <= ?
                            THEN 'train'

                        WHEN transaction_dt <= ?
                            THEN 'validation'

                        ELSE 'holdout'
                    END AS partition_name

                FROM joined
            )

            SELECT
                partition_name,
                COUNT(*) AS row_count,
                COUNT(DISTINCT transaction_id)
                    AS distinct_transaction_count,
                SUM(is_fraud) AS fraud_count,
                AVG(is_fraud) AS fraud_rate,
                MIN(transaction_dt) AS minimum_transaction_dt,
                MAX(transaction_dt) AS maximum_transaction_dt

            FROM partitioned

            GROUP BY partition_name
            ORDER BY partition_name
            """,
            [
                artifacts.train_features.path.as_posix(),
                artifacts.train_labels.path.as_posix(),
                training_cutoff,
                validation_cutoff,
            ],
        ).fetchall()

        metrics: dict[str, TemporalPartitionMetrics] = {}

        for row in rows:
            (
                partition_name,
                row_count,
                distinct_transaction_count,
                fraud_count,
                fraud_rate,
                minimum_transaction_dt,
                maximum_transaction_dt,
            ) = row

            values = (
                row_count,
                distinct_transaction_count,
                fraud_count,
                fraud_rate,
                minimum_transaction_dt,
                maximum_transaction_dt,
            )

            if any(value is None for value in values):
                raise TemporalSplitError(
                    f"Incomplete metrics for {partition_name}."
                )

            metrics[partition_name] = TemporalPartitionMetrics(
                partition_name=partition_name,
                row_count=int(row_count),
                distinct_transaction_count=int(
                    distinct_transaction_count
                ),
                fraud_count=int(fraud_count),
                fraud_rate=float(fraud_rate),
                minimum_transaction_dt=int(minimum_transaction_dt),
                maximum_transaction_dt=int(maximum_transaction_dt),
            )

        expected_partitions = {"train", "validation", "holdout"}

        if set(metrics) != expected_partitions:
            raise TemporalSplitError(
                "All three temporal partitions must be non-empty. "
                f"Observed partitions: {sorted(metrics)}."
            )

        total_partition_rows = sum(
            partition.row_count for partition in metrics.values()
        )

        if total_partition_rows != artifacts.train_features.row_count:
            raise TemporalSplitError(
                "Partition row counts do not reconcile with source features."
            )

        if total_partition_rows != artifacts.train_labels.row_count:
            raise TemporalSplitError(
                "Partition row counts do not reconcile with source labels."
            )

        return (
            metrics["train"],
            metrics["validation"],
            metrics["holdout"],
        )
