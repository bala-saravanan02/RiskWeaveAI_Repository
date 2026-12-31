
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal


class ETLExecutionStatus(StrEnum):
    SUCCESS = "success"
    FAILED = "failed"


class ETLStage(StrEnum):
    EXTRACTION = "extraction"
    TRANSFORMATION = "transformation"
    LOADING = "loading"


class ETLStageStatus(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


ParquetCompression = Literal["ZSTD", "SNAPPY", "GZIP", "UNCOMPRESSED"]


@dataclass(frozen=True, slots=True)
class ETLInputFiles:
    """Physical source files required by the IEEE-CIS ETL workflow."""

    train_transactions: Path
    train_identities: Path
    test_transactions: Path
    test_identities: Path
    sample_submission: Path

    def __post_init__(self) -> None:
        for name, path in (
            ("train_transactions", self.train_transactions),
            ("train_identities", self.train_identities),
            ("test_transactions", self.test_transactions),
            ("test_identities", self.test_identities),
            ("sample_submission", self.sample_submission),
        ):
            if not isinstance(path, Path):
                raise TypeError(f"{name} must be a pathlib.Path.")

            if not path.is_absolute():
                raise ValueError(f"{name} must use an absolute path.")


@dataclass(frozen=True, slots=True)
class ETLConfig:
    """Immutable configuration for an offline ETL execution."""

    dataset_id: str
    inputs: ETLInputFiles
    output_directory: Path

    memory_limit: str = "2GB"
    threads: int = 2
    parquet_compression: ParquetCompression = "ZSTD"
    overwrite: bool = False

    def __post_init__(self) -> None:
        if not self.dataset_id or not self.dataset_id.strip():
            raise ValueError("dataset_id cannot be empty.")

        if not isinstance(self.inputs, ETLInputFiles):
            raise TypeError("inputs must be an ETLInputFiles instance.")

        if not isinstance(self.output_directory, Path):
            raise TypeError("output_directory must be a pathlib.Path.")

        if not self.output_directory.is_absolute():
            raise ValueError("output_directory must be absolute.")

        if (
            not isinstance(self.threads, int)
            or isinstance(self.threads, bool)
            or self.threads <= 0
        ):
            raise ValueError("threads must be a positive integer.")

        if not self.memory_limit or not self.memory_limit.strip():
            raise ValueError("memory_limit cannot be empty.")

        if self.parquet_compression not in {
            "ZSTD",
            "SNAPPY",
            "GZIP",
            "UNCOMPRESSED",
        }:
            raise ValueError("Unsupported Parquet compression algorithm.")

        if not isinstance(self.overwrite, bool):
            raise TypeError("overwrite must be a boolean.")


@dataclass(frozen=True, slots=True)
class ETLArtifact:
    """Metadata describing one successfully generated output artifact."""

    artifact_name: str
    path: Path
    format: str
    row_count: int
    column_count: int
    size_bytes: int
    sha256: str

    def __post_init__(self) -> None:
        if not self.artifact_name.strip():
            raise ValueError("artifact_name cannot be empty.")

        if self.row_count < 0 or self.column_count < 0:
            raise ValueError("Artifact dimensions cannot be negative.")

        if self.size_bytes < 0:
            raise ValueError("Artifact size cannot be negative.")

        if len(self.sha256) != 64:
            raise ValueError("sha256 must contain 64 hexadecimal characters.")

        try:
            int(self.sha256, 16)
        except ValueError as exc:
            raise ValueError("Invalid SHA-256 digest.") from exc


@dataclass(frozen=True, slots=True)
class ETLStageResult:
    """Execution outcome of an individual ETL stage."""

    stage: ETLStage
    status: ETLStageStatus
    duration_seconds: float
    message: str | None = None

    def __post_init__(self) -> None:
        if self.duration_seconds < 0:
            raise ValueError("duration_seconds cannot be negative.")


@dataclass(frozen=True, slots=True)
class ETLExecutionReport:
    """Immutable summary of a complete ETL execution."""

    execution_id: str
    dataset_id: str
    status: ETLExecutionStatus
    stages: tuple[ETLStageResult, ...]
    artifacts: tuple[ETLArtifact, ...]
    started_at: str
    completed_at: str
    total_duration_seconds: float
    error_message: str | None = None

    def __post_init__(self) -> None:
        if not self.execution_id.strip():
            raise ValueError("execution_id cannot be empty.")

        if not self.dataset_id.strip():
            raise ValueError("dataset_id cannot be empty.")

        if self.total_duration_seconds < 0:
            raise ValueError("total_duration_seconds cannot be negative.")

        if (
            self.status is ETLExecutionStatus.SUCCESS
            and self.error_message is not None
        ):
            raise ValueError(
                "Successful executions cannot contain an error_message."
            )

        if (
            self.status is ETLExecutionStatus.FAILED
            and self.error_message is None
        ):
            raise ValueError(
                "Failed executions must contain an error_message."
            )
