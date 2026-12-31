from __future__ import annotations

import json
import os
import tempfile

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import duckdb

from fraud_detection_ml_service.eda.models import (
    EDAConfig,
    EDAInputArtifacts,
)
from fraud_detection_ml_service.etl.models import ETLArtifact


class MissingnessError(RuntimeError):
    """Raised when missingness analysis or validation fails."""


@dataclass(frozen=True, slots=True)
class ColumnMissingness:
    """Missing-value statistics for one feature."""

    column_name: str
    row_count: int
    null_count: int
    blank_count: int
    missing_count: int
    missing_percentage: float
    fraud_count_when_missing: int | None = None
    fraud_rate_when_missing: float | None = None
    fraud_count_when_present: int | None = None
    fraud_rate_when_present: float | None = None


@dataclass(frozen=True, slots=True)
class ArtifactMissingness:
    """Missingness statistics for one feature artifact."""

    artifact_name: str
    row_count: int
    column_count: int
    columns: tuple[ColumnMissingness, ...]


@dataclass(frozen=True, slots=True)
class MissingnessReport:
    """Complete train/test missingness analysis."""

    dataset_id: str
    source_etl_execution_id: str
    train: ArtifactMissingness
    test: ArtifactMissingness


class MissingnessAnalyzer:
    """
    Analyse SQL NULL and blank-string missingness in IEEE-CIS features.

    Training missingness is additionally evaluated against the fraud target.
    Source Parquet artifacts are read-only.
    """

    _IDENTITY_COLUMN = "TransactionID"
    _TARGET_COLUMN = "isFraud"
    _AGGREGATION_BATCH_SIZE = 32

    def analyze(
        self,
        config: EDAConfig,
        artifacts: EDAInputArtifacts,
    ) -> MissingnessReport:
        if not isinstance(config, EDAConfig):
            raise TypeError("config must be an EDAConfig instance.")

        if not isinstance(artifacts, EDAInputArtifacts):
            raise TypeError(
                "artifacts must be an EDAInputArtifacts instance."
            )

        temp_directory = Path("/tmp/riskweave_duckdb/eda")

        try:
            temp_directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            with duckdb.connect(
                database=":memory:",
                config={
                    "memory_limit": config.memory_limit,
                    "threads": str(config.threads),
                    "temp_directory": str(temp_directory),
                    "preserve_insertion_order": "false",
                },
            ) as connection:
                train_schema = self._discover_schema(
                    connection,
                    artifacts.train_features,
                )

                test_schema = self._discover_schema(
                    connection,
                    artifacts.test_features,
                )

                self._validate_feature_schemas(
                    train_schema,
                    test_schema,
                )

                self._validate_target_join(
                    connection=connection,
                    artifacts=artifacts,
                )

                train_result = self._analyze_training(
                    connection=connection,
                    features=artifacts.train_features,
                    labels=artifacts.train_labels,
                    schema=train_schema,
                )

                test_result = self._analyze_features(
                    connection=connection,
                    artifact=artifacts.test_features,
                    schema=test_schema,
                )

        except MissingnessError:
            raise

        except Exception as exc:
            raise MissingnessError(
                "Missingness analysis failed: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        return MissingnessReport(
            dataset_id=config.dataset_id,
            source_etl_execution_id=config.source_etl_execution_id,
            train=train_result,
            test=test_result,
        )


    def _analyze_training(
        self,
        connection: duckdb.DuckDBPyConnection,
        features: ETLArtifact,
        labels: ETLArtifact,
        schema: tuple[tuple[str, str], ...],
    ) -> ArtifactMissingness:
        columns: list[ColumnMissingness] = []
        expected_row_count: int | None = None

        for start in range(
            0,
            len(schema),
            self._AGGREGATION_BATCH_SIZE,
        ):
            batch = schema[
                start:start + self._AGGREGATION_BATCH_SIZE
            ]

            expressions = ["COUNT(*) AS total_rows"]

            for index, (column_name, _) in enumerate(batch):
                identifier = (
                    f"f.{self._quote_identifier(column_name)}"
                )
                missing = self._missing_expression(identifier)

                expressions.extend(
                    (
                        f"COUNT(*) FILTER "
                        f"(WHERE {identifier} IS NULL) AS c{index}_null",

                        f"COUNT(*) FILTER "
                        f"(WHERE {identifier} IS NOT NULL "
                        f"AND TRIM(CAST({identifier} AS VARCHAR)) = '') "
                        f"AS c{index}_blank",

                        f"COUNT(*) FILTER "
                        f"(WHERE {missing}) AS c{index}_missing",

                        f"COUNT(*) FILTER "
                        f"(WHERE {missing} AND l.isFraud = 1) "
                        f"AS c{index}_fraud_missing",

                        f"COUNT(*) FILTER "
                        f"(WHERE NOT ({missing})) "
                        f"AS c{index}_present",

                        f"COUNT(*) FILTER "
                        f"(WHERE NOT ({missing}) AND l.isFraud = 1) "
                        f"AS c{index}_fraud_present",
                    )
                )

            query = (
                "SELECT "
                + ", ".join(expressions)
                + """
                FROM read_parquet(?) AS f
                INNER JOIN read_parquet(?) AS l
                    ON f.TransactionID = l.TransactionID
                """
            )

            try:
                result = connection.execute(
                    query,
                    [str(features.path), str(labels.path)],
                ).fetchone()

            except duckdb.Error as exc:
                raise MissingnessError(
                    f"Training missingness aggregation failed "
                    f"for feature batch starting at {start}: {exc}"
                ) from exc

            if result is None:
                raise MissingnessError(
                    "Training missingness aggregation returned no result."
                )

            row_count = int(result[0])

            if expected_row_count is None:
                expected_row_count = row_count

            elif row_count != expected_row_count:
                raise MissingnessError(
                    "Training row count changed between aggregation batches."
                )

            offset = 1

            for column_name, _ in batch:
                null_count = int(result[offset])
                blank_count = int(result[offset + 1])
                missing_count = int(result[offset + 2])
                fraud_missing = int(result[offset + 3])
                present_count = int(result[offset + 4])
                fraud_present = int(result[offset + 5])
                offset += 6

                self._validate_counts(
                    column_name=column_name,
                    row_count=row_count,
                    null_count=null_count,
                    blank_count=blank_count,
                    missing_count=missing_count,
                )

                if (
                    fraud_missing > missing_count
                    or fraud_present > present_count
                    or fraud_missing + fraud_present > row_count
                ):
                    raise MissingnessError(
                        f"Invalid fraud counts for {column_name}."
                    )

                columns.append(
                    ColumnMissingness(
                        column_name=column_name,
                        row_count=row_count,
                        null_count=null_count,
                        blank_count=blank_count,
                        missing_count=missing_count,
                        missing_percentage=self._percentage(
                            missing_count,
                            row_count,
                        ),
                        fraud_count_when_missing=fraud_missing,
                        fraud_rate_when_missing=self._percentage(
                            fraud_missing,
                            missing_count,
                        ),
                        fraud_count_when_present=fraud_present,
                        fraud_rate_when_present=self._percentage(
                            fraud_present,
                            present_count,
                        ),
                    )
                )

            if offset != len(result):
                raise MissingnessError(
                    "Training missingness result layout mismatch."
                )

        if expected_row_count != features.row_count:
            raise MissingnessError(
                "Training join changed row cardinality: "
                f"expected {features.row_count}, "
                f"found {expected_row_count}."
            )

        return ArtifactMissingness(
            artifact_name=features.artifact_name,
            row_count=expected_row_count,
            column_count=len(columns),
            columns=tuple(columns),
        )


    def _analyze_features(
        self,
        connection: duckdb.DuckDBPyConnection,
        artifact: ETLArtifact,
        schema: tuple[tuple[str, str], ...],
    ) -> ArtifactMissingness:
        columns: list[ColumnMissingness] = []
        expected_row_count: int | None = None

        for start in range(
            0,
            len(schema),
            self._AGGREGATION_BATCH_SIZE,
        ):
            batch = schema[
                start:start + self._AGGREGATION_BATCH_SIZE
            ]

            expressions = ["COUNT(*) AS total_rows"]

            for index, (column_name, _) in enumerate(batch):
                identifier = self._quote_identifier(column_name)
                missing = self._missing_expression(identifier)

                expressions.extend(
                    (
                        f"COUNT(*) FILTER "
                        f"(WHERE {identifier} IS NULL) AS c{index}_null",

                        f"COUNT(*) FILTER "
                        f"(WHERE {identifier} IS NOT NULL "
                        f"AND TRIM(CAST({identifier} AS VARCHAR)) = '') "
                        f"AS c{index}_blank",

                        f"COUNT(*) FILTER "
                        f"(WHERE {missing}) AS c{index}_missing",
                    )
                )

            query = (
                "SELECT "
                + ", ".join(expressions)
                + " FROM read_parquet(?)"
            )

            try:
                result = connection.execute(
                    query,
                    [str(artifact.path)],
                ).fetchone()

            except duckdb.Error as exc:
                raise MissingnessError(
                    f"Test missingness aggregation failed "
                    f"for feature batch starting at {start}: {exc}"
                ) from exc

            if result is None:
                raise MissingnessError(
                    "Test missingness aggregation returned no result."
                )

            row_count = int(result[0])

            if expected_row_count is None:
                expected_row_count = row_count

            elif row_count != expected_row_count:
                raise MissingnessError(
                    "Test row count changed between aggregation batches."
                )

            offset = 1

            for column_name, _ in batch:
                null_count = int(result[offset])
                blank_count = int(result[offset + 1])
                missing_count = int(result[offset + 2])
                offset += 3

                self._validate_counts(
                    column_name=column_name,
                    row_count=row_count,
                    null_count=null_count,
                    blank_count=blank_count,
                    missing_count=missing_count,
                )

                columns.append(
                    ColumnMissingness(
                        column_name=column_name,
                        row_count=row_count,
                        null_count=null_count,
                        blank_count=blank_count,
                        missing_count=missing_count,
                        missing_percentage=self._percentage(
                            missing_count,
                            row_count,
                        ),
                    )
                )

            if offset != len(result):
                raise MissingnessError(
                    "Test missingness result layout mismatch."
                )

        if expected_row_count != artifact.row_count:
            raise MissingnessError(
                f"Test row-count mismatch: expected {artifact.row_count}, "
                f"found {expected_row_count}."
            )

        return ArtifactMissingness(
            artifact_name=artifact.artifact_name,
            row_count=expected_row_count,
            column_count=len(columns),
            columns=tuple(columns),
        )


    def _validate_target_join(
        self,
        connection: duckdb.DuckDBPyConnection,
        artifacts: EDAInputArtifacts,
    ) -> None:
        train_schema = self._discover_schema(
            connection,
            artifacts.train_features,
        )
        label_schema = self._discover_schema(
            connection,
            artifacts.train_labels,
        )

        train_columns = {name for name, _ in train_schema}
        label_columns = {name for name, _ in label_schema}

        if self._IDENTITY_COLUMN not in train_columns:
            raise MissingnessError(
                "Training features lack TransactionID."
            )

        if not {self._IDENTITY_COLUMN, self._TARGET_COLUMN}.issubset(
            label_columns
        ):
            raise MissingnessError(
                "Training labels must contain TransactionID and isFraud."
            )

        query = """
            SELECT
                (SELECT COUNT(*) FROM read_parquet(?)) AS train_rows,
                (SELECT COUNT(DISTINCT TransactionID)
                 FROM read_parquet(?)) AS train_distinct_ids,
                (SELECT COUNT(*) FROM read_parquet(?)) AS label_rows,
                (SELECT COUNT(DISTINCT TransactionID)
                 FROM read_parquet(?)) AS label_distinct_ids,
                (SELECT COUNT(*)
                 FROM read_parquet(?)
                 WHERE TransactionID IS NULL) AS null_label_ids,
                (SELECT COUNT(*)
                 FROM read_parquet(?)
                 WHERE isFraud IS NULL OR isFraud NOT IN (0, 1))
                 AS invalid_labels
        """

        try:
            result = connection.execute(
                query,
                [
                    str(artifacts.train_features.path),
                    str(artifacts.train_features.path),
                    str(artifacts.train_labels.path),
                    str(artifacts.train_labels.path),
                    str(artifacts.train_labels.path),
                    str(artifacts.train_labels.path),
                ],
            ).fetchone()

        except duckdb.Error as exc:
            raise MissingnessError(
                f"Training target integrity validation failed: {exc}"
            ) from exc

        if result is None:
            raise MissingnessError(
                "Training target integrity query returned no result."
            )

        (
            train_rows,
            train_distinct_ids,
            label_rows,
            label_distinct_ids,
            null_label_ids,
            invalid_labels,
        ) = map(int, result)

        if (
            train_rows != artifacts.train_features.row_count
            or train_distinct_ids != train_rows
        ):
            raise MissingnessError(
                "Training TransactionID values must be non-null "
                "and unique."
            )

        if (
            label_rows != artifacts.train_labels.row_count
            or label_distinct_ids != label_rows
            or null_label_ids != 0
        ):
            raise MissingnessError(
                "Label TransactionID values must be non-null and unique."
            )

        if train_rows != label_rows:
            raise MissingnessError(
                "Training feature and label row counts differ."
            )

        if invalid_labels != 0:
            raise MissingnessError(
                "Training labels contain null or non-binary values."
            )

        unmatched = connection.execute(
            """
            SELECT COUNT(*)
            FROM read_parquet(?) AS f
            LEFT JOIN read_parquet(?) AS l
                ON f.TransactionID = l.TransactionID
            WHERE l.TransactionID IS NULL
            """,
            [
                str(artifacts.train_features.path),
                str(artifacts.train_labels.path),
            ],
        ).fetchone()

        if unmatched is None or int(unmatched[0]) != 0:
            raise MissingnessError(
                "Training features contain unmatched target identities."
            )

    @staticmethod
    def _discover_schema(
        connection: duckdb.DuckDBPyConnection,
        artifact: ETLArtifact,
    ) -> tuple[tuple[str, str], ...]:
        try:
            rows = connection.execute(
                """
                DESCRIBE
                SELECT *
                FROM read_parquet(?)
                """,
                [str(artifact.path)],
            ).fetchall()

        except duckdb.Error as exc:
            raise MissingnessError(
                f"Cannot inspect {artifact.artifact_name}: {exc}"
            ) from exc

        schema = tuple(
            (str(row[0]), str(row[1]))
            for row in rows
        )

        names = [name for name, _ in schema]

        if not schema or len(names) != len(set(names)):
            raise MissingnessError(
                f"Invalid or duplicate schema in {artifact.artifact_name}."
            )

        return schema

    @staticmethod
    def _validate_feature_schemas(
        train_schema: tuple[tuple[str, str], ...],
        test_schema: tuple[tuple[str, str], ...],
    ) -> None:
        if train_schema != test_schema:
            raise MissingnessError(
                "Training and test feature schemas are not identical."
            )

    @staticmethod
    def _missing_expression(identifier: str) -> str:
        return (
            f"({identifier} IS NULL OR "
            f"TRIM(CAST({identifier} AS VARCHAR)) = '')"
        )

    @staticmethod
    def _quote_identifier(identifier: str) -> str:
        return '"' + identifier.replace('"', '""') + '"'

    @staticmethod
    def _percentage(
        numerator: int,
        denominator: int,
    ) -> float:
        return (
            numerator / denominator * 100.0
            if denominator > 0
            else 0.0
        )

    @staticmethod
    def _validate_counts(
        column_name: str,
        row_count: int,
        null_count: int,
        blank_count: int,
        missing_count: int,
    ) -> None:
        if not (
            0 <= null_count <= row_count
            and 0 <= blank_count <= row_count
            and 0 <= missing_count <= row_count
            and missing_count == null_count + blank_count
        ):
            raise MissingnessError(
                f"Invalid missingness counts for {column_name}."
            )


def write_missingness_report(
    report: MissingnessReport,
    output_path: Path,
) -> None:
    """Atomically persist missingness analysis as JSON."""

    if not isinstance(report, MissingnessReport):
        raise TypeError(
            "report must be a MissingnessReport instance."
        )

    if not isinstance(output_path, Path):
        raise TypeError("output_path must be a pathlib.Path.")

    if not output_path.is_absolute():
        raise ValueError("output_path must be absolute.")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = json.dumps(
        asdict(report),
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )

    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

            temporary_file.write(payload)
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(
            temporary_path,
            output_path,
        )

    except OSError as exc:
        raise MissingnessError(
            f"Failed to publish missingness report: {exc}"
        ) from exc

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)