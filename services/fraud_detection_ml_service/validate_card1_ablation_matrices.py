from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np

from fraud_detection_ml_service.modeling.feature_contract import (
    IEEE_CIS_FEATURE_CONTRACT,
)
from fraud_detection_ml_service.modeling.matrix_builder import (
    ModelMatrixBuilder,
)
from fraud_detection_ml_service.modeling.models import (
    FeaturePartitionArtifacts,
)


FEATURE_ROOT = (
    Path("data/processed/ieee_cis/model_features")
    / "edf8e90b-2f02-4f96-ac4d-b94c1e5d7e08"
).resolve()

EXECUTION_ID = str(uuid.uuid4())

OUTPUT_DIRECTORY = (
    Path("data/models/ieee_cis/lightgbm_card1_ablation")
    / EXECUTION_ID
    / "matrices"
).resolve()

BATCH_SIZE = 2048
CARD1_CATEGORICAL_INDEX = 1

EXPECTED_NUMERIC_FEATURES = 382
EXPECTED_CATEGORICAL_FEATURES = 48
EXPECTED_TOTAL_FEATURES = 430

EXPECTED_ROWS = {
    "training": 472_432,
    "validation": 118_108,
}


def make_partition(
    name: str,
) -> FeaturePartitionArtifacts:
    return FeaturePartitionArtifacts(
        numeric_features_path=(
            FEATURE_ROOT / f"{name}_numeric.npy"
        ),
        categorical_features_path=(
            FEATURE_ROOT / f"{name}_categorical.npy"
        ),
        labels_path=(
            FEATURE_ROOT / f"{name}_labels.npy"
        ),
        transaction_ids_path=(
            FEATURE_ROOT / f"{name}_transaction_ids.npy"
        ),
        row_count=EXPECTED_ROWS[name],
        numeric_feature_count=EXPECTED_NUMERIC_FEATURES,
        categorical_feature_count=49,
    )


def validate_matrix(
    name: str,
    partition: FeaturePartitionArtifacts,
    matrix_path: Path,
) -> None:
    matrix = np.load(
        matrix_path,
        mmap_mode="r",
        allow_pickle=False,
    )

    numeric = np.load(
        partition.numeric_features_path,
        mmap_mode="r",
        allow_pickle=False,
    )

    categorical = np.load(
        partition.categorical_features_path,
        mmap_mode="r",
        allow_pickle=False,
    )

    expected_shape = (
        partition.row_count,
        EXPECTED_TOTAL_FEATURES,
    )

    if matrix.shape != expected_shape:
        raise AssertionError(
            f"{name}: matrix shape mismatch: "
            f"{matrix.shape} != {expected_shape}"
        )

    if matrix.dtype != np.float32:
        raise AssertionError(
            f"{name}: matrix dtype must be float32."
        )

    if numeric.shape != (
        partition.row_count,
        EXPECTED_NUMERIC_FEATURES,
    ):
        raise AssertionError(
            f"{name}: numeric source shape mismatch."
        )

    if categorical.shape != (
        partition.row_count,
        49,
    ):
        raise AssertionError(
            f"{name}: categorical source shape mismatch."
        )

    for start in range(0, partition.row_count, BATCH_SIZE):
        end = min(start + BATCH_SIZE, partition.row_count)

        # Numeric features must remain unchanged.
        np.testing.assert_array_equal(
            matrix[start:end, :EXPECTED_NUMERIC_FEATURES],
            numeric[start:end],
        )

        # Preserve all categorical features except card1.
        expected_categorical = np.concatenate(
            (
                categorical[start:end, :CARD1_CATEGORICAL_INDEX],
                categorical[start:end, CARD1_CATEGORICAL_INDEX + 1:],
            ),
            axis=1,
        )

        np.testing.assert_array_equal(
            matrix[
                start:end,
                EXPECTED_NUMERIC_FEATURES:,
            ],
            expected_categorical,
        )

    print(f"\n{name.upper()}: PASS")
    print(f"Rows: {matrix.shape[0]:,}")
    print(f"Features: {matrix.shape[1]}")
    print(f"Numeric features: {EXPECTED_NUMERIC_FEATURES}")
    print(f"Categorical features: {EXPECTED_CATEGORICAL_FEATURES}")
    print(f"Dtype: {matrix.dtype}")
    print(f"Matrix: {matrix_path}")

    del matrix
    del numeric
    del categorical


def main() -> None:
    if (
        IEEE_CIS_FEATURE_CONTRACT.categorical_features[
            CARD1_CATEGORICAL_INDEX
        ]
        != "card1"
    ):
        raise AssertionError(
            "Canonical categorical feature ordering changed: "
            "index 1 is not card1."
        )

    if OUTPUT_DIRECTORY.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIRECTORY}"
        )

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=False,
    )

    builder = ModelMatrixBuilder(
        batch_size=BATCH_SIZE,
    )

    for name in ("training", "validation"):
        partition = make_partition(name)

        artifact = builder.build(
            partition=partition,
            output_path=(
                OUTPUT_DIRECTORY / f"{name}_matrix.npy"
            ),
            excluded_categorical_indices=(CARD1_CATEGORICAL_INDEX,),
        )

        expected_indices = tuple(
            range(
                EXPECTED_NUMERIC_FEATURES,
                EXPECTED_TOTAL_FEATURES,
            )
        )

        if artifact.row_count != partition.row_count:
            raise AssertionError(
                f"{name}: artifact row count mismatch."
            )

        if artifact.feature_count != EXPECTED_TOTAL_FEATURES:
            raise AssertionError(
                f"{name}: artifact feature count mismatch."
            )

        if (
            artifact.categorical_feature_indices
            != expected_indices
        ):
            raise AssertionError(
                f"{name}: categorical indices mismatch."
            )

        validate_matrix(
            name=name,
            partition=partition,
            matrix_path=artifact.matrix_path,
        )

    print("\nCARD1 ABLATION MATRIX VALIDATION: SUCCESS")
    print(f"Execution ID: {EXECUTION_ID}")
    print(f"Output directory: {OUTPUT_DIRECTORY}")


if __name__ == "__main__":
    main()
