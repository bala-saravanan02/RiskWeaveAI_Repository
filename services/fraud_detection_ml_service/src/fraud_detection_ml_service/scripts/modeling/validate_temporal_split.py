
from __future__ import annotations

from fraud_detection_ml_service.runs import required_execution_id

import os
from pathlib import Path

from fraud_detection_ml_service.eda.manifest_reader import (
    ETLManifestReader,
)
from fraud_detection_ml_service.modeling import (
    TemporalSplitConfig,
    TemporalSplitValidator,
)


ETL_EXECUTION_ID = required_execution_id("FRAUD_ETL_EXECUTION_ID")
DATASET_ID = "ieee_cis_fraud_detection"

TRAINING_CUTOFF = 10_437_996
VALIDATION_CUTOFF = 12_192_842


def main() -> None:
    project_root = Path(__file__).resolve().parents[4]

    etl_output_directory = (
        project_root / "data" / "processed" / "ieee_cis"
    )

    manifest_path = (
        etl_output_directory
        / "_executions"
        / f"{ETL_EXECUTION_ID}.json"
    )

    artifacts = ETLManifestReader().read(
        manifest_path=manifest_path.resolve(),
        expected_execution_id=ETL_EXECUTION_ID,
        expected_dataset_id=DATASET_ID,
    )

    config = TemporalSplitConfig(
        dataset_id=DATASET_ID,
        source_etl_execution_id=ETL_EXECUTION_ID,
        training_cutoff_transaction_dt=TRAINING_CUTOFF,
        validation_cutoff_transaction_dt=VALIDATION_CUTOFF,
        memory_limit="512MB",
        threads=1,
    )

    report = TemporalSplitValidator().validate(
        artifacts=artifacts,
        config=config,
    )

    print("\n========== TEMPORAL SPLIT REPORT ==========")
    print(f"Dataset:             {report.dataset_id}")
    print(f"ETL execution:       {report.source_etl_execution_id}")
    print(
        f"Training cutoff:     "
        f"{report.training_cutoff_transaction_dt:,}"
    )
    print(
        f"Validation cutoff:   "
        f"{report.validation_cutoff_transaction_dt:,}"
    )
    print(f"Total rows:          {report.total_row_count:,}")
    print(f"Feature count:       {report.feature_count}")

    for partition in (
        report.training,
        report.validation,
        report.holdout,
    ):
        print(f"\n========== {partition.partition_name.upper()} ==========")
        print(f"Rows:                 {partition.row_count:,}")
        print(
            f"Unique transactions:  "
            f"{partition.distinct_transaction_count:,}"
        )
        print(f"Fraud cases:          {partition.fraud_count:,}")
        print(f"Fraud rate:           {partition.fraud_rate:.4%}")
        print(
            f"Timestamp range:      "
            f"{partition.minimum_transaction_dt:,} - "
            f"{partition.maximum_transaction_dt:,}"
        )

    print("\n========== INTEGRITY VALIDATION ==========")
    print("Feature/label alignment: PASS")
    print("Global transaction uniqueness: PASS")
    print("Timestamp integrity: PASS")
    print("Binary label integrity: PASS")
    print("Three-way row reconciliation: PASS")
    print("Chronological ordering: PASS")
    print("Temporal partitioning: PASS")


if __name__ == "__main__":
    main()
