
from __future__ import annotations

import json
import os
import stat
import tempfile
import uuid

from pathlib import Path
from typing import Final

from fraud_detection_ml_service.etl.models import (
    ETLExecutionReport,
)


class ETLReportPersistenceError(RuntimeError):
    """Raised when an ETL execution report cannot be persisted."""


class ETLReportStore:
    """Persist immutable ETL execution reports as atomic JSON manifests."""

    _SCHEMA_VERSION: Final[str] = "1.0"
    _DIRECTORY_NAME: Final[str] = "_executions"

    def persist(
        self,
        report: ETLExecutionReport,
        output_directory: Path,
    ) -> Path:
        if not isinstance(report, ETLExecutionReport):
            raise TypeError(
                "report must be an ETLExecutionReport instance."
            )

        if not isinstance(output_directory, Path):
            raise TypeError(
                "output_directory must be a pathlib.Path."
            )

        if not output_directory.is_absolute():
            raise ValueError(
                "output_directory must be an absolute path."
            )

        self._validate_execution_id(report.execution_id)

        manifest_directory = (
            output_directory / self._DIRECTORY_NAME
        )

        manifest_path = (
            manifest_directory / f"{report.execution_id}.json"
        )

        temporary_path: Path | None = None

        try:
            output_directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            self._validate_directory(output_directory)

            manifest_directory.mkdir(
                exist_ok=True,
            )

            self._validate_directory(manifest_directory)

            if manifest_path.exists() or manifest_path.is_symlink():
                raise ETLReportPersistenceError(
                    f"Execution manifest already exists: {manifest_path}"
                )

            payload = self._serialize(report)

            file_descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{report.execution_id}.",
                suffix=".tmp",
                dir=manifest_directory,
            )

            temporary_path = Path(temporary_name)

            with os.fdopen(
                file_descriptor,
                mode="w",
                encoding="utf-8",
                newline="\n",
            ) as stream:
                json.dump(
                    payload,
                    stream,
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())

            # Atomic publication on the same filesystem.
            os.replace(
                temporary_path,
                manifest_path,
            )

            temporary_path = None

            return manifest_path

        except ETLReportPersistenceError:
            raise

        except (OSError, TypeError, ValueError) as exc:
            raise ETLReportPersistenceError(
                f"Unable to persist ETL execution report "
                f"{report.execution_id}: {exc}"
            ) from exc

        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    pass

    @classmethod
    def _serialize(
        cls,
        report: ETLExecutionReport,
    ) -> dict[str, object]:
        return {
            "schema_version": cls._SCHEMA_VERSION,
            "execution": {
                "execution_id": report.execution_id,
                "dataset_id": report.dataset_id,
                "status": report.status.value,
                "started_at": report.started_at,
                "completed_at": report.completed_at,
                "total_duration_seconds": (
                    report.total_duration_seconds
                ),
                "error_message": report.error_message,
            },
            "stages": [
                {
                    "stage": stage.stage.value,
                    "status": stage.status.value,
                    "duration_seconds": stage.duration_seconds,
                    "message": stage.message,
                }
                for stage in report.stages
            ],
            "artifacts": [
                {
                    "artifact_name": artifact.artifact_name,
                    "path": str(artifact.path),
                    "format": artifact.format,
                    "row_count": artifact.row_count,
                    "column_count": artifact.column_count,
                    "size_bytes": artifact.size_bytes,
                    "sha256": artifact.sha256,
                }
                for artifact in report.artifacts
            ],
        }

    @staticmethod
    def _validate_execution_id(execution_id: str) -> None:
        try:
            parsed = uuid.UUID(execution_id)
        except (ValueError, AttributeError) as exc:
            raise ETLReportPersistenceError(
                "execution_id must be a valid UUID."
            ) from exc

        if str(parsed) != execution_id:
            raise ETLReportPersistenceError(
                "execution_id must use canonical UUID representation."
            )

    @staticmethod
    def _validate_directory(path: Path) -> None:
        try:
            path_stat = path.lstat()
        except OSError as exc:
            raise ETLReportPersistenceError(
                f"Unable to inspect report directory {path}: {exc}"
            ) from exc

        if stat.S_ISLNK(path_stat.st_mode):
            raise ETLReportPersistenceError(
                f"Symbolic-link directories are not permitted: {path}"
            )

        if not stat.S_ISDIR(path_stat.st_mode):
            raise ETLReportPersistenceError(
                f"Report path is not a directory: {path}"
            )
