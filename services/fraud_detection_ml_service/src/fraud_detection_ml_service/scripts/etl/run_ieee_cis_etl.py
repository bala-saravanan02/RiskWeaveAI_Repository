
from pathlib import Path
import json
from dataclasses import asdict
from datetime import datetime, timezone

from fraud_detection_ml_service.etl.models import (
    ETLConfig,
    ETLInputFiles,
)
from fraud_detection_ml_service.etl.workflow import ETLWorkflow


SERVICE_ROOT = Path(__file__).resolve().parents[4]

RAW_DIRECTORY = (
    SERVICE_ROOT
    / "data"
    / "raw"
    / "ieee_cis"
    / "original"
)

OUTPUT_DIRECTORY = (
    SERVICE_ROOT
    / "data"
    / "processed"
    / "ieee_cis"
)


def main() -> int:
    config = ETLConfig(
        dataset_id="ieee_cis_fraud_detection",
        inputs=ETLInputFiles(
            train_transactions=RAW_DIRECTORY / "train_transaction.csv",
            train_identities=RAW_DIRECTORY / "train_identity.csv",
            test_transactions=RAW_DIRECTORY / "test_transaction.csv",
            test_identities=RAW_DIRECTORY / "test_identity.csv",
            sample_submission=RAW_DIRECTORY / "sample_submission.csv",
        ),
        output_directory=OUTPUT_DIRECTORY,
        memory_limit="1500MB",
        threads=1,
        parquet_compression="ZSTD",
    )

    workflow = ETLWorkflow()
    report = workflow.execute(config)

    print("\n========== IEEE-CIS ETL REPORT ==========")
    print(f"Execution ID: {report.execution_id}")
    print(f"Status:       {report.status.value}")
    print(f"Duration:     {report.total_duration_seconds:.2f}s")

    for stage in report.stages:
        print(
            f"{stage.stage.value:15} "
            f"{stage.status.value:10} "
            f"{stage.duration_seconds:.2f}s"
        )
        if stage.message:
            print(f"  {stage.message}")

    if report.artifacts:
        print("\n========== GENERATED ARTIFACTS ==========")

        for artifact in report.artifacts:
            print(f"Name:       {artifact.artifact_name}")
            print(f"Path:       {artifact.path}")
            print(f"Rows:       {artifact.row_count:,}")
            print(f"Columns:    {artifact.column_count}")
            print(f"Size:       {artifact.size_bytes:,} bytes")
            print(f"SHA-256:    {artifact.sha256}")
            print()

    if report.error_message:
        print(f"\nERROR: {report.error_message}")

    return 0 if report.status.value == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
