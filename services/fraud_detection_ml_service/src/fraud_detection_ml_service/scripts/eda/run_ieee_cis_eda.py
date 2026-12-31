
from __future__ import annotations

from pathlib import Path

from fraud_detection_ml_service.eda.models import EDAConfig
from fraud_detection_ml_service.eda.workflow import EDAWorkflow


SERVICE_ROOT = Path(__file__).resolve().parents[4]

ETL_OUTPUT_DIRECTORY = (
    SERVICE_ROOT
    / "data"
    / "processed"
    / "ieee_cis"
)

EDA_OUTPUT_DIRECTORY = (
    SERVICE_ROOT
    / "data"
    / "analysis"
    / "ieee_cis"
)

SOURCE_ETL_EXECUTION_ID = (
    "edf8e90b-2f02-4f96-ac4d-b94c1e5d7e08"
)


def main() -> int:
    config = EDAConfig(
        dataset_id="ieee_cis_fraud_detection",
        source_etl_execution_id=SOURCE_ETL_EXECUTION_ID,
        etl_output_directory=ETL_OUTPUT_DIRECTORY,
        output_directory=EDA_OUTPUT_DIRECTORY,
        memory_limit="512MB",
        threads=1,
        correlation_feature_limit=100,
        histogram_bins=30,
    )

    workflow = EDAWorkflow()
    report = workflow.run(config)

    print("\n========== IEEE-CIS EDA REPORT ==========")
    print(f"Execution ID:      {report.execution_id}")
    print(f"Source ETL ID:     {report.source_etl_execution_id}")
    print(f"Status:            {report.status.value}")
    print(f"Duration:          {report.total_duration_seconds:.2f}s")

    print("\n========== EDA STAGES ==========")

    for stage in report.stages:
        print(
            f"{stage.stage.value:22} "
            f"{stage.status.value:10} "
            f"{stage.duration_seconds:.2f}s"
        )

        if stage.message:
            print(f"  {stage.message}")

    if report.error_message:
        print(f"\nERROR: {report.error_message}")

    execution_directory = (
        EDA_OUTPUT_DIRECTORY
        / config.dataset_id
        / report.execution_id
    )

    print("\n========== EDA OUTPUT ==========")
    print(f"Execution directory: {execution_directory}")
    print(
        "Profile:             "
        f"{execution_directory / 'profiles' / 'dataset_profile.json'}"
    )
    print(
        "Execution report:    "
        f"{execution_directory / 'execution_report.json'}"
    )

    return 0 if report.status.value == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
