
from __future__ import annotations

from fraud_detection_ml_service.runs import required_execution_id

import json
from pathlib import Path

import numpy as np

from fraud_detection_ml_service.modeling.feature_contract import (
    IEEE_CIS_FEATURE_CONTRACT,
)


def main() -> None:
    project_root = Path(__file__).resolve().parents[4]

    execution_id = required_execution_id("FRAUD_ETL_EXECUTION_ID")

    output_directory = (
        project_root
        / "data"
        / "processed"
        / "ieee_cis"
        / "model_features"
        / execution_id
        / "temporal_70_10_20"
    )

    numeric_names = IEEE_CIS_FEATURE_CONTRACT.numeric_features
    categorical_names = (
        IEEE_CIS_FEATURE_CONTRACT.categorical_features
    )

    split_report_path = output_directory / "temporal_split_report.json"
    if not split_report_path.is_file():
        raise RuntimeError(f"Temporal split report is missing: {split_report_path}")
    split_report = json.loads(split_report_path.read_text(encoding="utf-8"))
    if split_report.get("source_etl_execution_id") != execution_id:
        raise RuntimeError("Feature artifacts do not match the selected ETL run.")
    expected = {
        name: int(record["row_count"])
        for name, record in split_report["partitions"].items()
    }
    if set(expected) != {"training", "validation", "holdout"}:
        raise RuntimeError("Temporal split report has invalid partitions.")

    vocabulary_path = (
        output_directory / "category_vocabularies.json"
    )

    if not vocabulary_path.is_file():
        raise RuntimeError("Category vocabulary artifact is missing.")

    with vocabulary_path.open(encoding="utf-8") as file:
        vocabularies = json.load(file)

    if set(vocabularies) != set(categorical_names):
        raise RuntimeError("Categorical vocabulary schema mismatch.")

    for column, vocabulary in vocabularies.items():
        if not isinstance(vocabulary, dict):
            raise RuntimeError(f"Invalid vocabulary: {column}")

        codes = sorted(vocabulary.values())

        if codes != list(range(len(codes))):
            raise RuntimeError(
                f"Non-contiguous category codes: {column}"
            )

    arrays: dict[str, dict[str, np.ndarray]] = {}

    for partition, rows in expected.items():
        paths = {
            "numeric": output_directory / f"{partition}_numeric.npy",
            "categorical": output_directory / f"{partition}_categorical.npy",
            "labels": output_directory / f"{partition}_labels.npy",
            "ids": output_directory / f"{partition}_transaction_ids.npy",
        }

        for name, path in paths.items():
            if not path.is_file():
                raise RuntimeError(f"Missing artifact: {path}")

        numeric = np.load(paths["numeric"], mmap_mode="r")
        categorical = np.load(paths["categorical"], mmap_mode="r")
        labels = np.load(paths["labels"], mmap_mode="r")
        ids = np.load(paths["ids"], mmap_mode="r")

        if numeric.shape != (rows, len(numeric_names)):
            raise RuntimeError(f"{partition}: numeric shape mismatch.")

        if categorical.shape != (rows, len(categorical_names)):
            raise RuntimeError(
                f"{partition}: categorical shape mismatch."
            )

        if labels.shape != (rows,) or ids.shape != (rows,):
            raise RuntimeError(f"{partition}: vector shape mismatch.")

        if numeric.dtype != np.float32:
            raise RuntimeError(f"{partition}: numeric dtype mismatch.")

        if categorical.dtype != np.int32:
            raise RuntimeError(
                f"{partition}: categorical dtype mismatch."
            )

        if labels.dtype != np.uint8:
            raise RuntimeError(f"{partition}: label dtype mismatch.")

        if ids.dtype != np.int64:
            raise RuntimeError(f"{partition}: ID dtype mismatch.")

        if not np.isin(labels, [0, 1]).all():
            raise RuntimeError(f"{partition}: invalid labels.")

        if not np.isfinite(numeric).all() and np.isinf(numeric).any():
            raise RuntimeError(f"{partition}: infinite numeric values.")

        if np.isnan(numeric).all():
            raise RuntimeError(f"{partition}: all numeric values are NaN.")

        if (categorical < -1).any():
            raise RuntimeError(
                f"{partition}: invalid negative category code."
            )

        for index, column in enumerate(categorical_names):
            max_code = len(vocabularies[column]) - 1

            if (categorical[:, index] > max_code).any():
                raise RuntimeError(
                    f"{partition}: invalid category code in {column}."
                )

        if np.unique(ids).size != rows:
            raise RuntimeError(
                f"{partition}: duplicate transaction IDs."
            )

        arrays[partition] = {
            "numeric": numeric,
            "categorical": categorical,
            "labels": labels,
            "ids": ids,
        }

        print(f"\n{partition.upper()}: PASS")
        print(f"Rows: {rows:,}")
        print(f"Numeric shape: {numeric.shape}")
        print(f"Categorical shape: {categorical.shape}")
        print(f"Fraud count: {int(labels.sum()):,}")
        print(f"Fraud rate: {labels.mean():.4%}")
        print(f"Unique IDs: {np.unique(ids).size:,}")

    train_ids = arrays["training"]["ids"]
    validation_ids = arrays["validation"]["ids"]
    holdout_ids = arrays["holdout"]["ids"]

    if np.intersect1d(
        train_ids,
        validation_ids,
        assume_unique=True,
    ).size:
        raise RuntimeError("Train/validation ID overlap detected.")

    if np.intersect1d(
        train_ids,
        holdout_ids,
        assume_unique=True,
    ).size or np.intersect1d(
        validation_ids,
        holdout_ids,
        assume_unique=True,
    ).size:
        raise RuntimeError("Temporal partition ID overlap detected.")

    print("\nTRAIN/VALIDATION ID DISJOINTNESS: PASS")
    print("FEATURE ARTIFACT VALIDATION: SUCCESS")


if __name__ == "__main__":
    main()
