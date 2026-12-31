
from __future__ import annotations

import time
import uuid

from datetime import datetime, timezone
from typing import Final

from fraud_detection_ml_service.etl.extract import (
    CSVExtractor,
    ExtractedDataset,
)
from fraud_detection_ml_service.etl.load import ParquetLoader
from fraud_detection_ml_service.etl.models import (
    ETLConfig,
    ETLExecutionReport,
    ETLExecutionStatus,
    ETLStage,
    ETLStageResult,
    ETLStageStatus,
)
from fraud_detection_ml_service.etl.transform import (
    DatasetTransformer,
    TransformedDataset,
)

from fraud_detection_ml_service.etl.report_store import (
    ETLReportStore,
    ETLReportPersistenceError,
)

class ETLWorkflowError(RuntimeError):
    """Raised when the ETL workflow cannot construct a valid execution report."""


class ETLWorkflow:
    """
    Coordinates the complete offline ETL execution.

    Responsibilities:
    - Generate a unique execution identifier.
    - Execute extraction, transformation, and loading in order.
    - Record stage durations and outcomes.
    - Stop execution immediately after a failed stage.
    - Close the shared DuckDB connection.
    """

    _STAGE_ORDER: Final[tuple[ETLStage, ...]] = (
        ETLStage.EXTRACTION,
        ETLStage.TRANSFORMATION,
        ETLStage.LOADING,
    )

    def __init__(
        self,
        extractor: CSVExtractor | None = None,
        transformer: DatasetTransformer | None = None,
        loader: ParquetLoader | None = None,
        report_store: ETLReportStore | None = None,
    ) -> None:
        self._extractor = extractor or CSVExtractor()
        self._transformer = transformer or DatasetTransformer()
        self._loader = loader or ParquetLoader()
        self._report_store = report_store or ETLReportStore()

    def execute(self, config: ETLConfig) -> ETLExecutionReport:
        """
        Execute the complete ETL workflow.

        Returns an execution report for both successful and failed runs.
        A failed stage prevents all subsequent stages from executing.
        """

        if not isinstance(config, ETLConfig):
            raise TypeError("config must be an ETLConfig instance.")

        execution_id = str(uuid.uuid4())
        started_at = self._utc_timestamp()
        execution_start = time.perf_counter()

        stage_results: list[ETLStageResult] = []
        artifacts = []

        extracted: ExtractedDataset | None = None
        transformed: TransformedDataset | None = None

        active_stage: ETLStage | None = None
        error_message: str | None = None

        try:
            # ---------------------------------------------------------
            # Stage 1: Extraction
            # ---------------------------------------------------------

            active_stage = ETLStage.EXTRACTION
            stage_start = time.perf_counter()

            extracted = self._extractor.extract(config)

            stage_duration = time.perf_counter() - stage_start

            stage_results.append(
                ETLStageResult(
                    stage=ETLStage.EXTRACTION,
                    status=ETLStageStatus.COMPLETED,
                    duration_seconds=stage_duration,
                    message=(
                        "Source extraction completed. "
                        f"Loaded {len(extracted.row_counts)} source relations."
                    ),
                )
            )

            active_stage = None

            # ---------------------------------------------------------
            # Stage 2: Transformation
            # ---------------------------------------------------------

            active_stage = ETLStage.TRANSFORMATION
            stage_start = time.perf_counter()

            transformed = self._transformer.transform(extracted)

            stage_duration = time.perf_counter() - stage_start

            stage_results.append(
                ETLStageResult(
                    stage=ETLStage.TRANSFORMATION,
                    status=ETLStageStatus.COMPLETED,
                    duration_seconds=stage_duration,
                    message=self._build_transformation_message(transformed),
                )
            )

            active_stage = None

            # ---------------------------------------------------------
            # Stage 3: Loading
            # ---------------------------------------------------------

            active_stage = ETLStage.LOADING
            stage_start = time.perf_counter()

            artifacts = self._loader.load(
                transformed=transformed,
                config=config,
                execution_id=execution_id,
            )

            stage_duration = time.perf_counter() - stage_start

            stage_results.append(
                ETLStageResult(
                    stage=ETLStage.LOADING,
                    status=ETLStageStatus.COMPLETED,
                    duration_seconds=stage_duration,
                    message=(
                        f"Successfully published {len(artifacts)} "
                        "verified Parquet artifacts."
                    ),
                )
            )

            active_stage = None

        except Exception as exc:
            error_message = (
                f"{type(exc).__name__}: {str(exc)}"
            )

            if active_stage is not None:
                stage_results.append(
                    ETLStageResult(
                        stage=active_stage,
                        status=ETLStageStatus.FAILED,
                        duration_seconds=(
                            time.perf_counter() - stage_start
                        ),
                        message=error_message,
                    )
                )

            failed_stage_index = (
                self._STAGE_ORDER.index(active_stage)
                if active_stage is not None
                else len(self._STAGE_ORDER)
            )

            for stage in self._STAGE_ORDER[failed_stage_index + 1:]:
                stage_results.append(
                    ETLStageResult(
                        stage=stage,
                        status=ETLStageStatus.SKIPPED,
                        duration_seconds=0.0,
                        message=(
                            "Skipped because an earlier ETL stage failed."
                        ),
                    )
                )

        finally:
            # The extracted and transformed datasets share one
            # DuckDB connection. Close it exactly once.
            if extracted is not None:
                extracted.close()

        total_duration = time.perf_counter() - execution_start
        completed_at = self._utc_timestamp()

        execution_status = (
            ETLExecutionStatus.SUCCESS
            if error_message is None
            else ETLExecutionStatus.FAILED
        )

        report = ETLExecutionReport(
            execution_id=execution_id,
            dataset_id=config.dataset_id,
            status=execution_status,
            stages=tuple(stage_results),
            artifacts=tuple(artifacts),
            started_at=started_at,
            completed_at=completed_at,
            total_duration_seconds=total_duration,
            error_message=error_message,
        )

        try:
            manifest_path = self._report_store.persist(
                report=report,
                output_directory=config.output_directory,
            )
        except ETLReportPersistenceError as exc:
            raise ETLWorkflowError(
                f"ETL execution {execution_id} completed with status "
                f"{execution_status.value}, but its execution report "
                f"could not be persisted: {exc}"
            ) from exc

        return report

    @staticmethod
    def _build_transformation_message(
        transformed: TransformedDataset,
    ) -> str:
        """Build a concise summary of the transformed dataset."""

        row_summary = ", ".join(
            f"{name}={count:,}"
            for name, count in transformed.row_counts.items()
        )

        identity_summary = ", ".join(
            f"{name}={count:,}"
            for name, count in transformed.identity_match_counts.items()
        )

        return (
            f"Transformation completed. Rows: [{row_summary}]. "
            f"Identity matches: [{identity_summary}]."
        )

    @staticmethod
    def _utc_timestamp() -> str:
        """Return an ISO-8601 UTC timestamp."""

        return datetime.now(timezone.utc).isoformat()
