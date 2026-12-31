
from __future__ import annotations

import uuid

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from fraud_detection_ml_service.etl.models import ETLArtifact


class EDAExecutionStatus(StrEnum):
    SUCCESS = "success"
    FAILED = "failed"


class EDAStage(StrEnum):
    ARTIFACT_VALIDATION = "artifact_validation"
    PROFILING = "profiling"
    MISSINGNESS = "missingness"
    DISTRIBUTIONS = "distributions"
    TARGET_ANALYSIS = "target_analysis"
    TEMPORAL_ANALYSIS = "temporal_analysis"
    CORRELATION = "correlation"
    IDENTITY_ANALYSIS = "identity_analysis"
    LEAKAGE_AUDIT = "leakage_audit"
    DISTRIBUTION_SHIFT = "distribution_shift"
    REPORTING = "reporting"


class EDAStageStatus(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class EDAInputArtifacts:
    """Canonical, verified ETL artifact references for EDA."""

    train_features: ETLArtifact
    train_labels: ETLArtifact
    test_features: ETLArtifact
    sample_submission: ETLArtifact

    def __post_init__(self) -> None:
        expected_names = (
            ("train_features", self.train_features),
            ("train_labels", self.train_labels),
            ("test_features", self.test_features),
            ("sample_submission", self.sample_submission),
        )

        for expected_name, artifact in expected_names:
            if not isinstance(artifact, ETLArtifact):
                raise TypeError(
                    f"{expected_name} must be an ETLArtifact."
                )

            if artifact.artifact_name != expected_name:
                raise ValueError(
                    f"Expected artifact name '{expected_name}', "
                    f"received '{artifact.artifact_name}'."
                )

            if artifact.format.lower() != "parquet":
                raise ValueError(
                    f"{expected_name} must use Parquet format."
                )

            if not artifact.path.is_absolute():
                raise ValueError(
                    f"{expected_name} must use an absolute path."
                )

        paths = [artifact.path for _, artifact in expected_names]

        if len(paths) != len(set(paths)):
            raise ValueError(
                "EDA input artifacts must reference distinct files."
            )


@dataclass(frozen=True, slots=True)
class EDAConfig:
    """Immutable configuration for a reproducible EDA execution."""

    dataset_id: str
    source_etl_execution_id: str
    etl_output_directory: Path
    output_directory: Path

    memory_limit: str = "1GB"
    threads: int = 1
    correlation_feature_limit: int = 100
    histogram_bins: int = 30
    overwrite: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_id, str) or not self.dataset_id.strip():
            raise ValueError("dataset_id must be a non-empty string.")

        if (
            not isinstance(self.source_etl_execution_id, str)
            or not self.source_etl_execution_id.strip()
        ):
            raise ValueError(
                "source_etl_execution_id must be a non-empty string."
            )

        try:
            parsed_id = uuid.UUID(self.source_etl_execution_id)
        except (ValueError, AttributeError) as exc:
            raise ValueError(
                "source_etl_execution_id must be a valid UUID."
            ) from exc

        if str(parsed_id) != self.source_etl_execution_id:
            raise ValueError(
                "source_etl_execution_id must use canonical UUID format."
            )

        for name, path in (
            ("etl_output_directory", self.etl_output_directory),
            ("output_directory", self.output_directory),
        ):
            if not isinstance(path, Path):
                raise TypeError(f"{name} must be a pathlib.Path.")

            if not path.is_absolute():
                raise ValueError(f"{name} must be absolute.")

        if not isinstance(self.memory_limit, str) or not self.memory_limit.strip():
            raise ValueError("memory_limit must be a non-empty string.")

        for name, value in (
            ("threads", self.threads),
            ("correlation_feature_limit", self.correlation_feature_limit),
            ("histogram_bins", self.histogram_bins),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")

            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        if not isinstance(self.overwrite, bool):
            raise TypeError("overwrite must be a boolean.")


@dataclass(frozen=True, slots=True)
class EDAStageResult:
    """Outcome and duration of one EDA processing stage."""

    stage: EDAStage
    status: EDAStageStatus
    duration_seconds: float
    message: str | None = None

    def __post_init__(self) -> None:
        if self.duration_seconds < 0:
            raise ValueError("duration_seconds cannot be negative.")


@dataclass(frozen=True, slots=True)
class EDAExecutionReport:
    """Immutable summary of an EDA execution."""

    execution_id: str
    dataset_id: str
    source_etl_execution_id: str
    status: EDAExecutionStatus
    stages: tuple[EDAStageResult, ...]
    started_at: str
    completed_at: str
    total_duration_seconds: float
    error_message: str | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("execution_id", self.execution_id),
            ("dataset_id", self.dataset_id),
            ("source_etl_execution_id", self.source_etl_execution_id),
            ("started_at", self.started_at),
            ("completed_at", self.completed_at),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")

        if not isinstance(self.status, EDAExecutionStatus):
            raise TypeError("status must be an EDAExecutionStatus.")

        if not isinstance(self.stages, tuple):
            raise TypeError("stages must be a tuple.")

        if not all(isinstance(stage, EDAStageResult) for stage in self.stages):
            raise TypeError("stages must contain EDAStageResult instances.")

        if self.total_duration_seconds < 0:
            raise ValueError("total_duration_seconds cannot be negative.")

        if (
            self.status is EDAExecutionStatus.SUCCESS
            and self.error_message is not None
        ):
            raise ValueError(
                "Successful EDA executions cannot contain an error_message."
            )

        if (
            self.status is EDAExecutionStatus.FAILED
            and (
                not isinstance(self.error_message, str)
                or not self.error_message.strip()
            )
        ):
            raise ValueError(
                "Failed EDA executions must contain an error_message."
            )
