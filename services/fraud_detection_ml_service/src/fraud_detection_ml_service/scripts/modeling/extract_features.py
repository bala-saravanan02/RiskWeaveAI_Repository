
from __future__ import annotations

import os
from pathlib import Path

from fraud_detection_ml_service.eda.manifest_reader import (
    ETLManifestReader,
)
from fraud_detection_ml_service.modeling.models import (
    FeatureExtractionConfig,
    TemporalSplitConfig,
)
from fraud_detection_ml_service.modeling.temporal_split import (
    TemporalSplitValidator,
)
from fraud_detection_ml_service.modeling.feature_extractor import (
    TemporalFeatureExtractor,
)


ETL_EXECUTION_ID = os.environ.get(
    "FRAUD_ETL_EXECUTION_ID",
    "edf8e90b-2f02-4f96-ac4d-b94c1e5d7e08",
)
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

    # Stage 1: Load and verify immutable ETL artifacts.
    artifacts = ETLManifestReader().read(
        manifest_path=manifest_path.resolve(),
        expected_execution_id=ETL_EXECUTION_ID,
        expected_dataset_id=DATASET_ID,
    )

    print("ETL manifest verification: PASS")

    # Stage 2: Validate the canonical three-way temporal split.
    split_config = TemporalSplitConfig(
        dataset_id=DATASET_ID,
        source_etl_execution_id=ETL_EXECUTION_ID,
        training_cutoff_transaction_dt=TRAINING_CUTOFF,
        validation_cutoff_transaction_dt=VALIDATION_CUTOFF,
        memory_limit="512MB",
        threads=1,
    )

    split_report = TemporalSplitValidator().validate(
        artifacts=artifacts,
        config=split_config,
    )

    print("Three-way temporal split validation: PASS")

    # Stage 3: Use a separate output directory.
    # Existing 80/20 artifacts remain untouched.
    output_directory = (
        project_root
        / "data"
        / "processed"
        / "ieee_cis"
        / "model_features"
        / ETL_EXECUTION_ID
        / "temporal_70_10_20"
    ).resolve()

    extraction_config = FeatureExtractionConfig(
        output_directory=output_directory,
        batch_size=2048,
        memory_limit="512MB",
        threads=1,
        overwrite=False,
    )

    # Stage 4: Extract all three partitions.
    extraction_artifacts = TemporalFeatureExtractor().extract(
        artifacts=artifacts,
        config=extraction_config,
        split_report=split_report,
    )

    print("\n========== FEATURE EXTRACTION REPORT ==========")
    print(f"Dataset:          {DATASET_ID}")
    print(f"ETL execution:    {ETL_EXECUTION_ID}")
    print(f"Split version:    temporal_70_10_20")
    print(
        f"Training cutoff:  "
        f"{TRAINING_CUTOFF:,}"
    )
    print(
        f"Validation cutoff: "
        f"{VALIDATION_CUTOFF:,}"
    )
    print(f"Output directory: {output_directory}")

    for name, partition in (
        ("TRAINING", extraction_artifacts.training),
        ("VALIDATION", extraction_artifacts.validation),
        ("HOLDOUT", extraction_artifacts.holdout),
    ):
        print(f"\n========== {name} ==========")
        print(f"Rows:                 {partition.row_count:,}")
        print(
            f"Numeric features:     "
            f"{partition.numeric_feature_count}"
        )
        print(
            f"Categorical features: "
            f"{partition.categorical_feature_count}"
        )
        print(
            f"Numeric matrix:       "
            f"{partition.numeric_features_path}"
        )
        print(
            f"Categorical matrix:   "
            f"{partition.categorical_features_path}"
        )
        print(f"Labels:               {partition.labels_path}")
        print(
            f"Transaction IDs:      "
            f"{partition.transaction_ids_path}"
        )

    print(
        "\nCategory vocabularies: "
        f"{extraction_artifacts.category_vocabulary_path}"
    )

    total_extracted = sum(
        partition.row_count
        for partition in (
            extraction_artifacts.training,
            extraction_artifacts.validation,
            extraction_artifacts.holdout,
        )
    )

    if total_extracted != split_report.total_row_count:
        raise RuntimeError(
            "Extracted partition rows do not reconcile "
            "with the validated temporal split."
        )

    print(f"\nTotal extracted rows: {total_extracted:,}")
    print("FEATURE EXTRACTION: SUCCESS")


if __name__ == "__main__":
    main()
