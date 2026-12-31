from __future__ import annotations

import json
import logging
import os

from dataclasses import asdict
from pathlib import Path

from fraud_detection_ml_service.modeling.feature_contract import (
    IEEE_CIS_FEATURE_CONTRACT,
)
from fraud_detection_ml_service.modeling.models import (
    FeatureExtractionArtifacts,
    FeaturePartitionArtifacts,
    ModelTrainingConfig,
)
from fraud_detection_ml_service.modeling.workflow import (
    LightGBMBaselineWorkflow,
)


ETL_EXECUTION_ID = os.environ.get(
    "FRAUD_ETL_EXECUTION_ID",
    "edf8e90b-2f02-4f96-ac4d-b94c1e5d7e08",
)

TRAINING_CUTOFF = 10_437_996
VALIDATION_CUTOFF = 12_192_842

EXPECTED_ROWS = {
    "training": 413_378,
    "validation": 59_054,
    "holdout": 118_108,
}

NUMERIC_FEATURE_COUNT = 382
CATEGORICAL_FEATURE_COUNT = 49


def build_partition(
    feature_root: Path,
    partition_name: str,
    row_count: int,
) -> FeaturePartitionArtifacts:
    return FeaturePartitionArtifacts(
        numeric_features_path=(
            feature_root / f"{partition_name}_numeric.npy"
        ),
        categorical_features_path=(
            feature_root / f"{partition_name}_categorical.npy"
        ),
        labels_path=(
            feature_root / f"{partition_name}_labels.npy"
        ),
        transaction_ids_path=(
            feature_root / f"{partition_name}_transaction_ids.npy"
        ),
        row_count=row_count,
        numeric_feature_count=NUMERIC_FEATURE_COUNT,
        categorical_feature_count=CATEGORICAL_FEATURE_COUNT,
    )


def build_artifacts(
    project_root: Path,
) -> FeatureExtractionArtifacts:

    feature_root = (
        project_root
        / "data"
        / "processed"
        / "ieee_cis"
        / "model_features"
        / ETL_EXECUTION_ID
        / "temporal_70_10_20"
    )

    return FeatureExtractionArtifacts(
        training=build_partition(
            feature_root,
            "training",
            EXPECTED_ROWS["training"],
        ),
        validation=build_partition(
            feature_root,
            "validation",
            EXPECTED_ROWS["validation"],
        ),
        holdout=build_partition(
            feature_root,
            "holdout",
            EXPECTED_ROWS["holdout"],
        ),
        category_vocabulary_path=(
            feature_root / "category_vocabularies.json"
        ),
        numeric_feature_names=(
            IEEE_CIS_FEATURE_CONTRACT.numeric_features
        ),
        categorical_feature_names=(
            IEEE_CIS_FEATURE_CONTRACT.categorical_features
        ),
        source_etl_execution_id=ETL_EXECUTION_ID,
        training_cutoff_transaction_dt=TRAINING_CUTOFF,
        validation_cutoff_transaction_dt=VALIDATION_CUTOFF,
        split_version="temporal_70_10_20",
    )


def validate_artifacts(
    artifacts: FeatureExtractionArtifacts,
) -> None:

    partitions = {
        "training": artifacts.training,
        "validation": artifacts.validation,
        "holdout": artifacts.holdout,
    }

    expected_total = sum(EXPECTED_ROWS.values())

    if sum(
        partition.row_count
        for partition in partitions.values()
    ) != expected_total:
        raise ValueError(
            "Partition row counts do not reconcile."
        )

    if artifacts.split_version != "temporal_70_10_20":
        raise ValueError("Unexpected temporal split version.")

    if (
        artifacts.training_cutoff_transaction_dt != TRAINING_CUTOFF
        or artifacts.validation_cutoff_transaction_dt
        != VALIDATION_CUTOFF
    ):
        raise ValueError("Unexpected temporal split cutoffs.")

    paths = [artifacts.category_vocabulary_path]

    for partition in partitions.values():
        paths.extend(
            [
                partition.numeric_features_path,
                partition.categorical_features_path,
                partition.labels_path,
                partition.transaction_ids_path,
            ]
        )

    missing = [
        path for path in paths
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing feature artifacts:\n"
            + "\n".join(str(path) for path in missing)
        )

    for name, partition in partitions.items():
        expected_rows = EXPECTED_ROWS[name]

        if partition.row_count != expected_rows:
            raise ValueError(
                f"Unexpected {name} row count: "
                f"{partition.row_count}."
            )

        if (
            partition.numeric_feature_count
            != NUMERIC_FEATURE_COUNT
            or partition.categorical_feature_count
            != CATEGORICAL_FEATURE_COUNT
        ):
            raise ValueError(
                f"Unexpected feature dimensions in {name}."
            )

    print("ARTIFACT VALIDATION: PASS")
    print(f"Split version: {artifacts.split_version}")

    for name, partition in partitions.items():
        print(f"{name.capitalize()} rows: {partition.row_count:,}")

    print(
        "Features: "
        f"{len(artifacts.numeric_feature_names) + len(artifacts.categorical_feature_names)}"
    )


def main() -> None:

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    project_root = Path(__file__).resolve().parents[4]

    artifacts = build_artifacts(project_root)

    validate_artifacts(artifacts)

    config = ModelTrainingConfig(
        output_directory=(
            project_root
            / "data"
            / "models"
            / "ieee_cis"
            / "lightgbm_baseline_temporal_70_10_20"
        ),
        num_boost_round=1000,
        early_stopping_rounds=100,
        log_period=25,
        checkpoint_interval=100,
        num_threads=1,
        random_seed=42,
        num_leaves=31,
        learning_rate=0.05,
        max_bin=127,
        min_data_in_leaf=100,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l1=0.0,
        lambda_l2=5.0,
        evaluation_threshold=0.5,
    )

    print("\n========== LIGHTGBM TEMPORAL BASELINE ==========")
    print(f"Output: {config.output_directory}")
    print(f"Training cutoff: {TRAINING_CUTOFF:,}")
    print(f"Validation cutoff: {VALIDATION_CUTOFF:,}")
    print(f"Boosting rounds: {config.num_boost_round}")
    print(f"Threads: {config.num_threads}")
    print(f"Maximum leaves: {config.num_leaves}")
    print(f"Maximum bins: {config.max_bin}")
    print("Holdout: RESERVED — NOT USED DURING TRAINING")

    workflow = LightGBMBaselineWorkflow(
        config=config,
        artifacts=artifacts,
    )

    report = workflow.run()

    print("\n========== TRAINING COMPLETED ==========")
    print(
        json.dumps(
            asdict(report),
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
