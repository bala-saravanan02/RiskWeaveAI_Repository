
from __future__ import annotations

from fraud_detection_ml_service.runs import required_execution_id

import csv
import tempfile
from pathlib import Path

import duckdb
import numpy as np

from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[4] / "data"

ETL_ID = required_execution_id("FRAUD_ETL_EXECUTION_ID")

BASELINE_EVAL_ID = required_execution_id("FRAUD_BASELINE_EVALUATION_ID")
ABLATION_EVAL_ID = required_execution_id("FRAUD_ABLATION_EVALUATION_ID")

BASELINE_THRESHOLD = 0.2397342471
ABLATION_THRESHOLD = 0.2699626615

FEATURE_ROOT = (
    ROOT / "processed" / "ieee_cis" / "model_features" / ETL_ID
)

ETL_FEATURE_PATH = (
    ROOT / "processed" / "ieee_cis" / ETL_ID / "train_features.parquet"
)

BASELINE_PREDICTIONS_PATH = (
    ROOT / "models" / "ieee_cis"
    / "lightgbm_baseline_evaluations"
    / BASELINE_EVAL_ID
    / "metrics" / "validation_predictions.npy"
)

ABLATION_PREDICTIONS_PATH = (
    ROOT / "models" / "ieee_cis"
    / "lightgbm_card1_ablation_evaluations"
    / ABLATION_EVAL_ID
    / "metrics" / "validation_predictions.npy"
)

WINDOW_COUNT = 4


def load_and_validate() -> tuple[np.ndarray, ...]:
    baseline = np.load(
        BASELINE_PREDICTIONS_PATH,
        mmap_mode="r",
    )
    ablation = np.load(
        ABLATION_PREDICTIONS_PATH,
        mmap_mode="r",
    )
    labels = np.load(
        FEATURE_ROOT / "validation_labels.npy",
        mmap_mode="r",
    )
    transaction_ids = np.load(
        FEATURE_ROOT / "validation_transaction_ids.npy",
        mmap_mode="r",
    )

    expected_rows = 118_108

    arrays = {
        "baseline": baseline,
        "ablation": ablation,
        "labels": labels,
        "transaction_ids": transaction_ids,
    }

    for name, array in arrays.items():
        if array.shape != (expected_rows,):
            raise ValueError(
                f"{name}: unexpected shape {array.shape}"
            )

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Validation labels are not binary.")

    if len(np.unique(transaction_ids)) != expected_rows:
        raise ValueError("Validation transaction IDs are not unique.")

    for name, predictions in [
        ("baseline", baseline),
        ("ablation", ablation),
    ]:
        if not np.isfinite(predictions).all():
            raise ValueError(f"{name}: non-finite predictions.")

        if predictions.min() < 0 or predictions.max() > 1:
            raise ValueError(f"{name}: invalid probability range.")

    print("PREDICTION AND LABEL ALIGNMENT: PASS")
    print(f"Rows: {expected_rows:,}")
    print(f"Fraud labels: {int(labels.sum()):,}")

    return baseline, ablation, labels, transaction_ids


def recover_chronological_order(
    transaction_ids: np.ndarray,
) -> np.ndarray:

    # Use a temporary CSV to transfer validation IDs to DuckDB
    # without constructing a large SQL IN clause.
    with tempfile.TemporaryDirectory() as temp_dir:

        ids_csv = Path(temp_dir) / "validation_ids.csv"

        with ids_csv.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.writer(file)
            writer.writerow(["row_index", "TransactionID"])

            writer.writerows(
                (index, int(transaction_id))
                for index, transaction_id in enumerate(
                    transaction_ids
                )
            )

        connection = duckdb.connect(":memory:")

        try:
            connection.execute(
                "SET threads = 1"
            )

            result = connection.execute(
                """
                SELECT
                    v.row_index,
                    TRY_CAST(f.TransactionDT AS BIGINT) AS transaction_dt
                FROM read_csv_auto(
                    ?,
                    header = true,
                    columns = {
                        'row_index': 'BIGINT',
                        'TransactionID': 'BIGINT'
                    }
                ) AS v
                INNER JOIN read_parquet(?) AS f
                    ON v.TransactionID =
                       TRY_CAST(f.TransactionID AS BIGINT)
                ORDER BY
                    TRY_CAST(f.TransactionDT AS BIGINT),
                    TRY_CAST(f.TransactionID AS BIGINT)
                """,
                [
                    str(ids_csv),
                    str(ETL_FEATURE_PATH),
                ],
            ).fetchall()

        finally:
            connection.close()

    if len(result) != len(transaction_ids):
        raise ValueError(
            "Could not recover timestamps for every validation row."
        )

    if any(row[1] is None for row in result):
        raise ValueError("Missing or invalid TransactionDT values.")

    chronological_indices = np.asarray(
        [row[0] for row in result],
        dtype=np.int64,
    )

    timestamps = np.asarray(
        [row[1] for row in result],
        dtype=np.int64,
    )

    if len(np.unique(chronological_indices)) != len(transaction_ids):
        raise ValueError("Duplicate or missing validation row indices.")

    if np.any(np.diff(timestamps) < 0):
        raise ValueError("Chronological ordering validation failed.")

    print("CHRONOLOGICAL ORDER RECOVERY: PASS")
    print(f"Timestamp range: {timestamps.min()} - {timestamps.max()}")

    return chronological_indices


def calculate_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:

    predicted = predictions >= threshold

    return {
        "roc_auc": float(roc_auc_score(labels, predictions)),
        "average_precision": float(
            average_precision_score(labels, predictions)
        ),
        "precision": float(
            precision_score(labels, predicted, zero_division=0)
        ),
        "recall": float(
            recall_score(labels, predicted, zero_division=0)
        ),
        "f1": float(
            f1_score(labels, predicted, zero_division=0)
        ),
        "fraud_count": int(labels.sum()),
        "predicted_fraud_count": int(predicted.sum()),
    }


def main() -> None:

    baseline, ablation, labels, transaction_ids = (
        load_and_validate()
    )

    chronological_indices = recover_chronological_order(
        transaction_ids
    )

    # Sorting is applied identically to labels and both prediction
    # arrays, preserving row-level pairing.
    labels = np.asarray(labels)[chronological_indices]
    baseline = np.asarray(baseline)[chronological_indices]
    ablation = np.asarray(ablation)[chronological_indices]

    boundaries = np.linspace(
        0,
        len(labels),
        WINDOW_COUNT + 1,
        dtype=np.int64,
    )

    print("\n========== PAIRED TEMPORAL ANALYSIS ==========")

    for window_index in range(WINDOW_COUNT):

        start = int(boundaries[window_index])
        end = int(boundaries[window_index + 1])

        window_labels = labels[start:end]
        baseline_scores = baseline[start:end]
        ablation_scores = ablation[start:end]

        if len(np.unique(window_labels)) != 2:
            raise ValueError(
                f"Window {window_index + 1} lacks both classes."
            )

        baseline_metrics = calculate_metrics(
            window_labels,
            baseline_scores,
            BASELINE_THRESHOLD,
        )

        ablation_metrics = calculate_metrics(
            window_labels,
            ablation_scores,
            ABLATION_THRESHOLD,
        )

        print(
            f"\n---------- WINDOW {window_index + 1} ----------"
        )
        print(f"Rows: {len(window_labels):,}")
        print(f"Fraud: {int(window_labels.sum()):,}")

        for metric in (
            "roc_auc",
            "average_precision",
            "precision",
            "recall",
            "f1",
        ):
            baseline_value = baseline_metrics[metric]
            ablation_value = ablation_metrics[metric]

            delta = ablation_value - baseline_value

            print(
                f"{metric:20s} "
                f"Baseline={baseline_value:.6f} | "
                f"Ablation={ablation_value:.6f} | "
                f"Delta={delta:+.6f}"
            )

        print(
            "Predicted frauds      "
            f"Baseline={baseline_metrics['predicted_fraud_count']} | "
            f"Ablation={ablation_metrics['predicted_fraud_count']}"
        )

    print("\nTEMPORAL ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
