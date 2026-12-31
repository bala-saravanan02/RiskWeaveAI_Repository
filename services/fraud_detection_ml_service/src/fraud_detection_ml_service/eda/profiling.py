
from __future__ import annotations

import json
import os
import tempfile

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

import duckdb

from fraud_detection_ml_service.eda.models import (
    EDAConfig,
    EDAInputArtifacts,
)
from fraud_detection_ml_service.etl.models import ETLArtifact


_NUMERIC_TYPES: Final[tuple[str, ...]] = (
    "TINYINT",
    "SMALLINT",
    "INTEGER",
    "BIGINT",
    "HUGEINT",
    "UTINYINT",
    "USMALLINT",
    "UINTEGER",
    "UBIGINT",
    "FLOAT",
    "DOUBLE",
    "REAL",
    "DECIMAL",
)


class ProfilingError(RuntimeError):
    """Raised when dataset profiling cannot complete safely."""


@dataclass(frozen=True, slots=True)
class ColumnProfile:
    """Statistical and structural profile of one dataset column."""

    column_name: str
    data_type: str
    null_count: int
    null_percentage: float
    approximate_distinct_count: int
    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None
    standard_deviation: float | None = None


@dataclass(frozen=True, slots=True)
class ArtifactProfile:
    """Complete structural profile of one Parquet artifact."""

    artifact_name: str
    artifact_path: str
    row_count: int
    column_count: int
    size_bytes: int
    sha256: str
    columns: tuple[ColumnProfile, ...]


@dataclass(frozen=True, slots=True)
class DatasetProfile:
    """Collection of profiles generated from the EDA input artifacts."""

    dataset_id: str
    source_etl_execution_id: str
    artifacts: tuple[ArtifactProfile, ...]


class DatasetProfiler:
    """
    Profiles Parquet artifacts using DuckDB.

    Each artifact is inspected using:
      1. Schema discovery.
      2. One aggregate query covering all columns and row count.
      3. Validation against ETL artifact metadata.

    The complete dataset is never materialized in Python memory.
    """

    def profile(
        self,
        config: EDAConfig,
        artifacts: EDAInputArtifacts,
    ) -> DatasetProfile:
        if not isinstance(config, EDAConfig):
            raise TypeError("config must be an EDAConfig instance.")

        if not isinstance(artifacts, EDAInputArtifacts):
            raise TypeError(
                "artifacts must be an EDAInputArtifacts instance."
            )

        profiles: list[ArtifactProfile] = []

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

                input_artifacts = (
                    artifacts.train_features,
                    artifacts.train_labels,
                    artifacts.test_features,
                    artifacts.sample_submission,
                )

                for artifact in input_artifacts:
                    profiles.append(
                        self._profile_artifact(
                            connection=connection,
                            artifact=artifact,
                        )
                    )

        except ProfilingError:
            raise

        except Exception as exc:
            raise ProfilingError(
                f"Dataset profiling failed: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        return DatasetProfile(
            dataset_id=config.dataset_id,
            source_etl_execution_id=config.source_etl_execution_id,
            artifacts=tuple(profiles),
        )

    def _profile_artifact(
        self,
        connection: duckdb.DuckDBPyConnection,
        artifact: ETLArtifact,
    ) -> ArtifactProfile:
        self._validate_artifact(artifact)

        schema = self._discover_schema(
            connection=connection,
            artifact=artifact,
        )

        if len(schema) != artifact.column_count:
            raise ProfilingError(
                f"Schema mismatch for {artifact.artifact_name}: "
                f"expected {artifact.column_count} columns, "
                f"found {len(schema)}."
            )

        columns = self._aggregate_columns(
            connection=connection,
            artifact=artifact,
            schema=schema,
        )

        return ArtifactProfile(
            artifact_name=artifact.artifact_name,
            artifact_path=str(artifact.path),
            row_count=artifact.row_count,
            column_count=len(schema),
            size_bytes=artifact.size_bytes,
            sha256=artifact.sha256,
            columns=columns,
        )

    @staticmethod
    def _validate_artifact(
        artifact: ETLArtifact,
    ) -> None:
        try:
            file_stat = artifact.path.lstat()

        except OSError as exc:
            raise ProfilingError(
                f"Cannot access artifact "
                f"{artifact.artifact_name}: {exc}"
            ) from exc

        if artifact.path.is_symlink() or not artifact.path.is_file():
            raise ProfilingError(
                f"Artifact must be a regular, non-symlink file: "
                f"{artifact.artifact_name}"
            )

        if file_stat.st_size != artifact.size_bytes:
            raise ProfilingError(
                f"File-size mismatch for {artifact.artifact_name}: "
                f"expected {artifact.size_bytes}, "
                f"found {file_stat.st_size}."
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
            raise ProfilingError(
                f"Schema discovery failed for "
                f"{artifact.artifact_name}: {exc}"
            ) from exc

        schema = tuple(
            (str(row[0]), str(row[1]))
            for row in rows
        )

        if not schema:
            raise ProfilingError(
                f"Artifact {artifact.artifact_name} has no columns."
            )

        column_names = [name for name, _ in schema]

        if len(column_names) != len(set(column_names)):
            raise ProfilingError(
                f"Duplicate column names found in "
                f"{artifact.artifact_name}."
            )

        return schema

    @classmethod
    def _aggregate_columns(
        cls,
        connection: duckdb.DuckDBPyConnection,
        artifact: ETLArtifact,
        schema: tuple[tuple[str, str], ...],
    ) -> tuple[ColumnProfile, ...]:
        expressions: list[str] = [
            "COUNT(*) AS total_rows",
        ]

        for index, (column_name, data_type) in enumerate(schema):
            identifier = cls._quote_identifier(column_name)

            expressions.extend(
                (
                    f"COUNT(*) FILTER "
                    f"(WHERE {identifier} IS NULL) AS c{index}_null",
                    f"APPROX_COUNT_DISTINCT("
                    f"CAST({identifier} AS VARCHAR)) "
                    f"AS c{index}_distinct",
                )
            )

            if cls._is_numeric_type(data_type):
                expressions.extend(
                    (
                        f"MIN({identifier}) AS c{index}_min",
                        f"MAX({identifier}) AS c{index}_max",
                        f"AVG(CAST({identifier} AS DOUBLE)) "
                        f"AS c{index}_mean",
                        f"STDDEV_SAMP(CAST({identifier} AS DOUBLE)) "
                        f"AS c{index}_stddev",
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
            raise ProfilingError(
                f"Column aggregation failed for "
                f"{artifact.artifact_name}: {exc}"
            ) from exc

        if result is None:
            raise ProfilingError(
                f"No aggregate result for {artifact.artifact_name}."
            )

        row_count = int(result[0])

        if row_count != artifact.row_count:
            raise ProfilingError(
                f"Row-count mismatch for {artifact.artifact_name}: "
                f"expected {artifact.row_count}, found {row_count}."
            )

        profiles: list[ColumnProfile] = []
        offset = 1

        for column_name, data_type in schema:
            null_count = int(result[offset])
            distinct_count = int(result[offset + 1])
            offset += 2

            minimum: float | None = None
            maximum: float | None = None
            mean: float | None = None
            standard_deviation: float | None = None

            if cls._is_numeric_type(data_type):
                minimum = cls._optional_float(result[offset])
                maximum = cls._optional_float(result[offset + 1])
                mean = cls._optional_float(result[offset + 2])
                standard_deviation = cls._optional_float(
                    result[offset + 3]
                )
                offset += 4

            if null_count < 0 or null_count > row_count:
                raise ProfilingError(
                    f"Invalid null count for {column_name}: "
                    f"{null_count}."
                )

            if distinct_count < 0:
                raise ProfilingError(
                    f"Invalid approximate distinct count for "
                    f"{column_name}: {distinct_count}."
                )

            null_percentage = (
                (null_count / row_count) * 100.0
                if row_count > 0
                else 0.0
            )

            profiles.append(
                ColumnProfile(
                    column_name=column_name,
                    data_type=data_type,
                    null_count=null_count,
                    null_percentage=null_percentage,
                    approximate_distinct_count=distinct_count,
                    minimum=minimum,
                    maximum=maximum,
                    mean=mean,
                    standard_deviation=standard_deviation,
                )
            )

        if offset != len(result):
            raise ProfilingError(
                f"Aggregate result layout mismatch for "
                f"{artifact.artifact_name}: "
                f"consumed {offset} values, received {len(result)}."
            )

        return tuple(profiles)

    @staticmethod
    def _quote_identifier(identifier: str) -> str:
        """Safely quote a dynamically discovered SQL identifier."""

        return '"' + identifier.replace('"', '""') + '"'

    @staticmethod
    def _is_numeric_type(data_type: str) -> bool:
        normalized = data_type.upper()
        return normalized.startswith(_NUMERIC_TYPES)

    @staticmethod
    def _optional_float(value: Any) -> float | None:
        if value is None:
            return None

        return float(value)


def write_profile_report(
    profile: DatasetProfile,
    output_path: Path,
) -> None:
    """Atomically persist the complete dataset profile as JSON."""

    if not isinstance(profile, DatasetProfile):
        raise TypeError("profile must be a DatasetProfile instance.")

    if not isinstance(output_path, Path):
        raise TypeError("output_path must be a pathlib.Path.")

    if not output_path.is_absolute():
        raise ValueError("output_path must be absolute.")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = json.dumps(
        asdict(profile),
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
        raise ProfilingError(
            f"Failed to publish profiling report: {exc}"
        ) from exc

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
