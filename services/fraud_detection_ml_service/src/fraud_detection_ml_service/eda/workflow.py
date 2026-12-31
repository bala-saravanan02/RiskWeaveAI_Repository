
from __future__ import annotations

import json
import os
import re
import tempfile
import time
import uuid
from fraud_detection_ml_service.eda.missingness import (
    MissingnessAnalyzer,
    MissingnessReport,
    write_missingness_report,
)
from fraud_detection_ml_service.eda.models import (
    EDAConfig,
    EDAExecutionReport,
    EDAExecutionStatus,
    EDAInputArtifacts,
    EDAStage,
    EDAStageResult,
    EDAStageStatus,
)

from datetime import datetime, timezone
from pathlib import Path

from fraud_detection_ml_service.eda.manifest_reader import (
    ETLManifestReader,
)

from fraud_detection_ml_service.eda.profiling import (
    DatasetProfiler,
    DatasetProfile,
    write_profile_report,
)

from fraud_detection_ml_service.eda.distributions import (
    DistributionAnalyzer,
    DistributionReport,
    write_distribution_report,
)

class EDAWorkflowError(RuntimeError):
    """Raised when EDA orchestration or report publication fails."""


class EDAWorkflow:
    """
    Orchestrates a reproducible EDA execution.

    The workflow owns:
      1. Execution identity and output isolation.
      2. ETL manifest resolution and artifact verification.
      3. Dataset profiling.
      4. Atomic profile and execution-report publication.

    Profiling implementation remains encapsulated in DatasetProfiler.
    """

    _DATASET_ID_PATTERN = re.compile(
        r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
    )

    _PROFILE_DIRECTORY = "profiles"
    _PROFILE_FILENAME = "dataset_profile.json"
    _EXECUTION_REPORT_FILENAME = "execution_report.json"

    def __init__(
    self,
    manifest_reader: ETLManifestReader | None = None,
    profiler: DatasetProfiler | None = None,
    missingness_analyzer: MissingnessAnalyzer | None = None,
    distribution_analyzer: DistributionAnalyzer | None = None,
) -> None:
        self._manifest_reader = (
            manifest_reader
            if manifest_reader is not None
            else ETLManifestReader()
        )

        self._profiler = (
            profiler
            if profiler is not None
            else DatasetProfiler()
        )

        self._missingness_analyzer = (
            missingness_analyzer
            if missingness_analyzer is not None
            else MissingnessAnalyzer()
        )

        self._distribution_analyzer = (
            distribution_analyzer
            if distribution_analyzer is not None
            else DistributionAnalyzer()
        )

        if not isinstance(
            self._distribution_analyzer,
            DistributionAnalyzer,
        ):
            raise TypeError(
                "distribution_analyzer must be a DistributionAnalyzer instance."
            )

        if not isinstance(
            self._missingness_analyzer,
            MissingnessAnalyzer,
        ):
            raise TypeError(
                "missingness_analyzer must be a MissingnessAnalyzer instance."
            )

        if not isinstance(self._manifest_reader, ETLManifestReader):
            raise TypeError(
                "manifest_reader must be an ETLManifestReader instance."
            )

        if not isinstance(self._profiler, DatasetProfiler):
            raise TypeError(
                "profiler must be a DatasetProfiler instance."
            )

    def run(
        self,
        config: EDAConfig,
    ) -> EDAExecutionReport:
        """Execute the configured EDA pipeline."""

        if not isinstance(config, EDAConfig):
            raise TypeError("config must be an EDAConfig instance.")

        self._validate_dataset_id(config.dataset_id)

        execution_id = str(uuid.uuid4())
        started_at = self._utc_now()
        execution_start = time.perf_counter()

        stage_results: list[EDAStageResult] = []
        execution_directory_created = False

        execution_directory = (
            config.output_directory
            / config.dataset_id
            / execution_id
        )

        try:
            self._create_execution_directory(
            execution_directory
            )
            execution_directory_created = True

            artifacts = self._execute_artifact_validation(
                config=config,
                stage_results=stage_results,
            )

            profile = self._execute_profiling(
                config=config,
                artifacts=artifacts,
                stage_results=stage_results,
            )

            self._execute_missingness(
                config=config,
                artifacts=artifacts,
                execution_directory=execution_directory,
                stage_results=stage_results,
            )

            self._execute_distributions(
                config=config,
                artifacts=artifacts,
                execution_directory=execution_directory,
                stage_results=stage_results,
            )

            self._execute_profile_publication(
                profile=profile,
                execution_directory=execution_directory,
                stage_results=stage_results,
            )

            completed_at = self._utc_now()

            report = EDAExecutionReport(
                execution_id=execution_id,
                dataset_id=config.dataset_id,
                source_etl_execution_id=(
                    config.source_etl_execution_id
                ),
                status=EDAExecutionStatus.SUCCESS,
                stages=tuple(stage_results),
                started_at=started_at,
                completed_at=completed_at,
                total_duration_seconds=(
                    time.perf_counter() - execution_start
                ),
            )

        except Exception as exc:
            completed_at = self._utc_now()

            error_message = (
                f"{type(exc).__name__}: {exc}"
            )

            report = EDAExecutionReport(
                execution_id=execution_id,
                dataset_id=config.dataset_id,
                source_etl_execution_id=(
                    config.source_etl_execution_id
                ),
                status=EDAExecutionStatus.FAILED,
                stages=tuple(stage_results),
                started_at=started_at,
                completed_at=completed_at,
                total_duration_seconds=(
                    time.perf_counter() - execution_start
                ),
                error_message=error_message,
            )

            if execution_directory_created:
                try:
                    self._persist_execution_report(
                        report,
                        execution_directory,
                    )
                except Exception as persistence_exc:
                    raise EDAWorkflowError(
                        "EDA execution failed and its execution "
                        "report could not be persisted. "
                        f"Execution ID: {execution_id}. "
                        f"Original error: {error_message}. "
                        f"Persistence error: {persistence_exc}"
                    ) from persistence_exc

            return report

        self._persist_execution_report(
            report,
            execution_directory,
        )

        return report

    def _execute_artifact_validation(
        self,
        config: EDAConfig,
        stage_results: list[EDAStageResult],
    ) -> EDAInputArtifacts:
        started = time.perf_counter()

        try:
            standard_manifest_path = (
                config.etl_output_directory
                / "_executions"
                / f"{config.source_etl_execution_id}.json"
            )

            legacy_record_path = (
                config.etl_output_directory
                / "_legacy_artifacts"
                / f"{config.source_etl_execution_id}.json"
            )

            if (
                standard_manifest_path.exists()
                or standard_manifest_path.is_symlink()
            ):
                artifacts = self._manifest_reader.read(
                    manifest_path=standard_manifest_path,
                    expected_execution_id=(
                        config.source_etl_execution_id
                    ),
                    expected_dataset_id=config.dataset_id,
                )
                source_description = "Standard ETL execution manifest"

            else:
                artifacts = (
                    self._manifest_reader.read_legacy_artifact_record(
                        record_path=legacy_record_path,
                        expected_execution_id=(
                            config.source_etl_execution_id
                        ),
                        expected_dataset_id=config.dataset_id,
                    )
                )
                source_description = "Verified legacy artifact record"

        except Exception as exc:
            stage_results.append(
                EDAStageResult(
                    stage=EDAStage.ARTIFACT_VALIDATION,
                    status=EDAStageStatus.FAILED,
                    duration_seconds=time.perf_counter() - started,
                    message=f"{type(exc).__name__}: {exc}",
                )
            )
            raise

        stage_results.append(
            EDAStageResult(
                stage=EDAStage.ARTIFACT_VALIDATION,
                status=EDAStageStatus.COMPLETED,
                duration_seconds=time.perf_counter() - started,
                message=(
                    f"{source_description} and all four artifacts verified."
                ),
            )
        )

        return artifacts
    def _execute_profiling(
        self,
        config: EDAConfig,
        artifacts: EDAInputArtifacts,
        stage_results: list[EDAStageResult],
    ) -> DatasetProfile:
        started = time.perf_counter()

        try:
            profile = self._profiler.profile(
                config=config,
                artifacts=artifacts,
            )

        except Exception as exc:
            stage_results.append(
                EDAStageResult(
                    stage=EDAStage.PROFILING,
                    status=EDAStageStatus.FAILED,
                    duration_seconds=(
                        time.perf_counter() - started
                    ),
                    message=f"{type(exc).__name__}: {exc}",
                )
            )
            raise

        stage_results.append(
            EDAStageResult(
                stage=EDAStage.PROFILING,
                status=EDAStageStatus.COMPLETED,
                duration_seconds=time.perf_counter() - started,
                message=(
                    f"Profiled {len(profile.artifacts)} ETL artifacts."
                ),
            )
        )

        return profile

    def _execute_profile_publication(
        self,
        profile: DatasetProfile,
        execution_directory: Path,
        stage_results: list[EDAStageResult],
    ) -> None:
        started = time.perf_counter()

        try:
            profile_directory = (
                execution_directory / self._PROFILE_DIRECTORY
            )

            profile_path = (
                profile_directory / self._PROFILE_FILENAME
            )

            write_profile_report(
                profile=profile,
                output_path=profile_path,
            )

        except Exception as exc:
            stage_results.append(
                EDAStageResult(
                    stage=EDAStage.REPORTING,
                    status=EDAStageStatus.FAILED,
                    duration_seconds=(
                        time.perf_counter() - started
                    ),
                    message=f"{type(exc).__name__}: {exc}",
                )
            )
            raise

        stage_results.append(
            EDAStageResult(
                stage=EDAStage.REPORTING,
                status=EDAStageStatus.COMPLETED,
                duration_seconds=time.perf_counter() - started,
                message="Dataset profile atomically published.",
            )
        )

    @classmethod
    def _create_execution_directory(
        cls,
        execution_directory: Path,
    ) -> None:
        try:
            execution_directory.mkdir(
                parents=True,
                exist_ok=False,
            )


        except FileExistsError as exc:
            raise EDAWorkflowError(
                f"EDA execution directory already exists: "
                f"{execution_directory}"
            ) from exc

        except OSError as exc:
            raise EDAWorkflowError(
                f"Cannot create EDA execution directory: "
                f"{execution_directory}: {exc}"
            ) from exc

    @classmethod
    def _persist_execution_report(
        cls,
        report: EDAExecutionReport,
        execution_directory: Path,
    ) -> None:
        report_path = (
            execution_directory
            / cls._EXECUTION_REPORT_FILENAME
        )

        payload = json.dumps(
            {
                "schema_version": "1.0",
                "execution": {
                    "execution_id": report.execution_id,
                    "dataset_id": report.dataset_id,
                    "source_etl_execution_id": (
                        report.source_etl_execution_id
                    ),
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
                        "duration_seconds": (
                            stage.duration_seconds
                        ),
                        "message": stage.message,
                    }
                    for stage in report.stages
                ],
            },
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

        temporary_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=execution_directory,
                prefix=".execution_report.",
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
                report_path,
            )

        except OSError as exc:
            raise EDAWorkflowError(
                f"Cannot persist EDA execution report: {exc}"
            ) from exc

        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @classmethod
    def _validate_dataset_id(
        cls,
        dataset_id: str,
    ) -> None:
        if not cls._DATASET_ID_PATTERN.fullmatch(dataset_id):
            raise ValueError(
                "dataset_id must contain only letters, digits, "
                "periods, underscores, and hyphens, and must "
                "start with a letter or digit."
            )

        if dataset_id in {".", ".."}:
            raise ValueError("Invalid dataset_id.")

    @staticmethod
    def _utc_now() -> str:
        return (
            datetime.now(timezone.utc)
            .isoformat()
            .replace("+00:00", "Z")
        )

    def _execute_missingness(
        self,
        config: EDAConfig,
        artifacts: EDAInputArtifacts,
        execution_directory: Path,
        stage_results: list[EDAStageResult],
    ) -> MissingnessReport:
        started = time.perf_counter()

        try:
            report = self._missingness_analyzer.analyze(
                config=config,
                artifacts=artifacts,
            )

            output_path = (
                execution_directory
                / "missingness"
                / "missingness_report.json"
            )

            write_missingness_report(
                report=report,
                output_path=output_path,
            )

        except Exception as exc:
            stage_results.append(
                EDAStageResult(
                    stage=EDAStage.MISSINGNESS,
                    status=EDAStageStatus.FAILED,
                    duration_seconds=time.perf_counter() - started,
                    message=f"{type(exc).__name__}: {exc}",
                )
            )
            raise

        stage_results.append(
            EDAStageResult(
                stage=EDAStage.MISSINGNESS,
                status=EDAStageStatus.COMPLETED,
                duration_seconds=time.perf_counter() - started,
                message=(
                    f"Analysed {report.train.column_count} training "
                    f"and {report.test.column_count} test features."
                ),
            )
        )

        return report
    def _execute_distributions(
    self,
    config: EDAConfig,
    artifacts: EDAInputArtifacts,
    execution_directory: Path,
    stage_results: list[EDAStageResult],
) -> DistributionReport:
        started = time.perf_counter()

        try:
            report = self._distribution_analyzer.analyze(
                config=config,
                artifacts=artifacts,
            )

            output_path = (
                execution_directory
                / "distributions"
                / "distribution_report.json"
            )

            write_distribution_report(
                report=report,
                output_path=output_path,
            )

        except Exception as exc:
            stage_results.append(
                EDAStageResult(
                    stage=EDAStage.DISTRIBUTIONS,
                    status=EDAStageStatus.FAILED,
                    duration_seconds=time.perf_counter() - started,
                    message=f"{type(exc).__name__}: {exc}",
                )
            )
            raise

        stage_results.append(
            EDAStageResult(
                stage=EDAStage.DISTRIBUTIONS,
                status=EDAStageStatus.COMPLETED,
                duration_seconds=time.perf_counter() - started,
                message=(
                    f"Analysed distributions for "
                    f"{report.feature_count} features."
                ),
            )
        )

        return report