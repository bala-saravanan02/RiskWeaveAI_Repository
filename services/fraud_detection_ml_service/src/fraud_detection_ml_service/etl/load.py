
from __future__ import annotations

import hashlib
import os
import shutil
import stat
import tempfile
import uuid
from pathlib import Path

import duckdb

from fraud_detection_ml_service.etl.models import (
    ETLArtifact,
    ETLConfig,
)
from fraud_detection_ml_service.etl.transform import (
    TransformedDataset,
)


class LoadingError(RuntimeError):
    """Raised when Parquet persistence or publication fails."""


class ParquetLoader:
    """Persist transformed DuckDB relations as verified Parquet artifacts."""

    _ARTIFACT_NAMES = (
        "train_features",
        "train_labels",
        "test_features",
        "sample_submission",
    )

    def load(
        self,
        transformed: TransformedDataset,
        config: ETLConfig,
        execution_id: str,
    ) -> tuple[ETLArtifact, ...]:
        """
        Write and atomically publish one complete ETL execution directory.

        The output directory is the parent of the execution-specific
        publication directory.
        """
        self._validate_execution_id(execution_id)

        output_root = config.output_directory
        self._prepare_output_root(output_root)

        final_directory = output_root / execution_id

        if final_directory.exists() or final_directory.is_symlink():
            raise LoadingError(
                f"Execution output already exists: {final_directory}"
            )

        staging_directory = Path(
            tempfile.mkdtemp(
                prefix=f".{execution_id}.staging-",
                dir=output_root,
            )
        )

        published = False

        try:
            artifacts = self._write_and_verify_artifacts(
                transformed=transformed,
                config=config,
                staging_directory=staging_directory,
            )

            self._verify_artifact_set(
                artifacts=artifacts,
                expected_names=self._ARTIFACT_NAMES,
            )

            self._publish_directory(
                staging_directory=staging_directory,
                final_directory=final_directory,
            )

            published = True

            return tuple(
                ETLArtifact(
                    artifact_name=artifact.artifact_name,
                    path=final_directory / artifact.path.name,
                    format=artifact.format,
                    row_count=artifact.row_count,
                    column_count=artifact.column_count,
                    size_bytes=artifact.size_bytes,
                    sha256=artifact.sha256,
                )
                for artifact in artifacts
            )

        except Exception as exc:
            if not published:
                shutil.rmtree(staging_directory, ignore_errors=True)

            if isinstance(exc, LoadingError):
                raise

            raise LoadingError(
                f"Parquet loading failed: {exc}"
            ) from exc

    def _write_and_verify_artifacts(
        self,
        transformed: TransformedDataset,
        config: ETLConfig,
        staging_directory: Path,
    ) -> tuple[ETLArtifact, ...]:
        artifacts: list[ETLArtifact] = []

        for name in self._ARTIFACT_NAMES:
            relation = transformed.get_relation(name)

            output_path = staging_directory / f"{name}.parquet"

            try:
                relation.write_parquet(
                    str(output_path),
                    compression=config.parquet_compression.lower(),
                    row_group_size=16_384,
                )
            except duckdb.Error as exc:
                raise LoadingError(
                    f"Unable to write Parquet artifact {name}: {exc}"
                ) from exc

            artifacts.append(
                self._inspect_artifact(
                    connection=transformed.connection,
                    artifact_name=name,
                    path=output_path,
                    expected_row_count=transformed.row_counts[name],
                    expected_column_names=tuple(relation.columns),
                )
            )

        return tuple(artifacts)

    @staticmethod
    def _inspect_artifact(
        connection: duckdb.DuckDBPyConnection,
        artifact_name: str,
        path: Path,
        expected_row_count: int,
        expected_column_names: tuple[str, ...],
    ) -> ETLArtifact:
        try:
            file_stat = path.lstat()
        except OSError as exc:
            raise LoadingError(
                f"Cannot inspect generated artifact {path}: {exc}"
            ) from exc

        if not stat.S_ISREG(file_stat.st_mode):
            raise LoadingError(
                f"Generated artifact is not a regular file: {path}"
            )

        if file_stat.st_size <= 0:
            raise LoadingError(
                f"Generated artifact is empty: {path}"
            )

        try:
            metadata = connection.execute(
                """
                SELECT COUNT(*) AS row_count
                FROM read_parquet(?)
                """,
                [str(path)],
            ).fetchall()

            parquet_columns = connection.execute(
                """
                DESCRIBE
                SELECT *
                FROM read_parquet(?)
                """,
                [str(path)],
            ).fetchall()

        except duckdb.Error as exc:
            raise LoadingError(
                f"Unable to verify Parquet artifact {path}: {exc}"
            ) from exc

        actual_row_count = int(metadata[0][0])

        actual_column_names = tuple(
            column[0] for column in parquet_columns
        )

        actual_column_count = len(actual_column_names)
        expected_column_count = len(expected_column_names)

        if actual_column_names != expected_column_names:
            raise LoadingError(
                f"Column schema mismatch for {artifact_name}: "
                f"expected {expected_column_names}, "
                f"received {actual_column_names}."
            )

        if actual_row_count != expected_row_count:
            raise LoadingError(
                f"Row count mismatch for {artifact_name}: "
                f"expected {expected_row_count}, "
                f"received {actual_row_count}."
            )

        if actual_column_count != expected_column_count:
            raise LoadingError(
                f"Column count mismatch for {artifact_name}: "
                f"expected {expected_column_count}, "
                f"received {actual_column_count}."
            )

        checksum = ParquetLoader._calculate_sha256(path)

        return ETLArtifact(
            artifact_name=artifact_name,
            path=path,
            format="parquet",
            row_count=actual_row_count,
            column_count=actual_column_count,
            size_bytes=file_stat.st_size,
            sha256=checksum,
        )

    @staticmethod
    def _calculate_sha256(path: Path) -> str:
        digest = hashlib.sha256()

        try:
            with path.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    digest.update(chunk)

        except OSError as exc:
            raise LoadingError(
                f"Unable to calculate SHA-256 for {path}: {exc}"
            ) from exc

        return digest.hexdigest()

    @staticmethod
    def _validate_execution_id(execution_id: str) -> None:
        if not isinstance(execution_id, str) or not execution_id:
            raise LoadingError(
                "execution_id must be a non-empty string."
            )

        try:
            parsed = uuid.UUID(execution_id)
        except ValueError as exc:
            raise LoadingError(
                "execution_id must be a valid UUID."
            ) from exc

        if str(parsed) != execution_id:
            raise LoadingError(
                "execution_id must use canonical UUID representation."
            )

    @staticmethod
    def _prepare_output_root(output_root: Path) -> None:
        try:
            output_root.mkdir(
                parents=True,
                exist_ok=True,
            )

            root_stat = output_root.lstat()

        except OSError as exc:
            raise LoadingError(
                f"Unable to prepare output directory: {exc}"
            ) from exc

        if stat.S_ISLNK(root_stat.st_mode):
            raise LoadingError(
                "Output root cannot be a symbolic link."
            )

        if not stat.S_ISDIR(root_stat.st_mode):
            raise LoadingError(
                "Output root must be a directory."
            )

    @staticmethod
    def _verify_artifact_set(
        artifacts: tuple[ETLArtifact, ...],
        expected_names: tuple[str, ...],
    ) -> None:
        actual_names = tuple(
            artifact.artifact_name
            for artifact in artifacts
        )

        if len(actual_names) != len(set(actual_names)):
            raise LoadingError(
                "Duplicate artifact names were generated."
            )

        if set(actual_names) != set(expected_names):
            raise LoadingError(
                "Generated artifact set does not match the "
                "required output contract."
            )

    @staticmethod
    def _publish_directory(
        staging_directory: Path,
        final_directory: Path,
    ) -> None:
        if final_directory.exists() or final_directory.is_symlink():
            raise LoadingError(
                f"Refusing to overwrite existing execution: "
                f"{final_directory}"
            )

        try:
            os.rename(
                staging_directory,
                final_directory,
            )

        except OSError as exc:
            raise LoadingError(
                f"Unable to publish ETL output directory: {exc}"
            ) from exc
