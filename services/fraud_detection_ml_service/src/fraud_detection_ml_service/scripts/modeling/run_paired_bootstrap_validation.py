from __future__ import annotations

from fraud_detection_ml_service.runs import required_execution_id

import json
import logging
import uuid

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[4]

ETL_EXECUTION_ID = (
    required_execution_id("FRAUD_ETL_EXECUTION_ID")
)

BASELINE_EVALUATION_ID = (
    required_execution_id("FRAUD_BASELINE_EVALUATION_ID")
)

ABLATION_EVALUATION_ID = (
    required_execution_id("FRAUD_ABLATION_EVALUATION_ID")
)

FEATURE_ROOT = (
    PROJECT_ROOT
    / "data/processed/ieee_cis/model_features"
    / ETL_EXECUTION_ID
)

ETL_FEATURE_PATH = (
    PROJECT_ROOT
    / "data/processed/ieee_cis"
    / ETL_EXECUTION_ID
    / "train_features.parquet"
)

BASELINE_PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "data/models/ieee_cis/lightgbm_baseline_evaluations"
    / BASELINE_EVALUATION_ID
    / "metrics/validation_predictions.npy"
)

ABLATION_PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "data/models/ieee_cis/lightgbm_card1_ablation_evaluations"
    / ABLATION_EVALUATION_ID
    / "metrics/validation_predictions.npy"
)

VALIDATION_LABELS_PATH = (
    FEATURE_ROOT / "validation_labels.npy"
)

VALIDATION_IDS_PATH = (
    FEATURE_ROOT / "validation_transaction_ids.npy"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data/models/ieee_cis/paired_bootstrap_evaluations"
)

BOOTSTRAP_REPLICATES = 1000
RANDOM_SEED = 20261231
WINDOW_COUNT = 4

LOG = logging.getLogger("paired_bootstrap_validation")


class BootstrapValidationError(RuntimeError):
    pass


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(message)s"
        ),
    )


def load_array(path: Path, expected_dtype=None) -> np.ndarray:
    if not path.is_file():
        raise BootstrapValidationError(
            f"Required artifact does not exist: {path}"
        )

    array = np.load(path, mmap_mode="r")

    if array.ndim != 1:
        raise BootstrapValidationError(
            f"Expected one-dimensional array: {path}"
        )

    if expected_dtype is not None:
        if array.dtype != expected_dtype:
            raise BootstrapValidationError(
                f"Unexpected dtype for {path}: "
                f"{array.dtype}; expected {expected_dtype}"
            )

    return array


def validate_inputs(
    labels: np.ndarray,
    baseline: np.ndarray,
    ablation: np.ndarray,
    transaction_ids: np.ndarray,
) -> None:
    lengths = {
        len(labels),
        len(baseline),
        len(ablation),
        len(transaction_ids),
    }

    if len(lengths) != 1:
        raise BootstrapValidationError(
            "Validation artifact lengths do not match."
        )

    if not np.isin(labels, [0, 1]).all():
        raise BootstrapValidationError(
            "Labels contain values outside {0, 1}."
        )

    if np.unique(labels).size != 2:
        raise BootstrapValidationError(
            "Validation labels must contain both classes."
        )

    for name, predictions in (
        ("baseline", baseline),
        ("ablation", ablation),
    ):
        if not np.isfinite(predictions).all():
            raise BootstrapValidationError(
                f"{name} predictions contain non-finite values."
            )

        if (
            np.any(predictions < 0)
            or np.any(predictions > 1)
        ):
            raise BootstrapValidationError(
                f"{name} predictions are outside [0, 1]."
            )

    if np.unique(transaction_ids).size != len(transaction_ids):
        raise BootstrapValidationError(
            "Validation TransactionIDs are not unique."
        )


def recover_validation_timestamps(
    transaction_ids: np.ndarray,
) -> np.ndarray:
    """
    Recover TransactionDT using a bounded Parquet scan.

    Preserves the exact input TransactionID ordering.

    Memory:
        O(N_validation) for the lookup and output array.
        DuckDB fetches only bounded batches.

    Time:
        O(N_training + N_validation) expected.
    """

    if not ETL_FEATURE_PATH.is_file():
        raise BootstrapValidationError(
            f"ETL feature artifact missing: {ETL_FEATURE_PATH}"
        )

    transaction_count = len(transaction_ids)

    # Map each validation TransactionID to its original position.
    positions = {
        int(transaction_id): index
        for index, transaction_id
        in enumerate(transaction_ids)
    }

    if len(positions) != transaction_count:
        raise BootstrapValidationError(
            "Validation TransactionIDs are not unique."
        )

    timestamps = np.full(
        transaction_count,
        -1,
        dtype=np.int64,
    )

    recovered_count = 0

    con = duckdb.connect(database=":memory:")

    try:
        con.execute("SET memory_limit = '512MB'")
        con.execute("SET threads = 1")
        con.execute("SET preserve_insertion_order = false")

        parquet_path = ETL_FEATURE_PATH.as_posix()
        escaped_path = parquet_path.replace("'", "''")

        query = f"""
            SELECT
                TransactionID,
                TransactionDT
            FROM read_parquet('{escaped_path}')
        """

        cursor = con.execute(query)

        while True:
            batch = cursor.fetchmany(8192)

            if not batch:
                break

            for transaction_id, transaction_dt in batch:
                position = positions.get(
                    int(transaction_id)
                )

                if position is None:
                    continue

                if timestamps[position] != -1:
                    raise BootstrapValidationError(
                        "Duplicate TransactionID encountered "
                        "during timestamp recovery: "
                        f"{transaction_id}"
                    )

                timestamps[position] = int(transaction_dt)
                recovered_count += 1

    finally:
        con.close()

    if recovered_count != transaction_count:
        raise BootstrapValidationError(
            "Timestamp recovery incomplete. "
            f"Expected={transaction_count}, "
            f"Recovered={recovered_count}"
        )

    if np.any(timestamps < 0):
        raise BootstrapValidationError(
            "Recovered timestamps contain invalid values."
        )

    return timestamps

def calculate_bootstrap_metrics(
    labels: np.ndarray,
    baseline: np.ndarray,
    ablation: np.ndarray,
    replicates: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """
    Paired stratified bootstrap.

    Each replicate uses identical transaction indices
    for baseline and ablation.

    Resampling is stratified by the binary target.
    """

    positive_indices = np.flatnonzero(labels == 1)
    negative_indices = np.flatnonzero(labels == 0)

    positive_count = len(positive_indices)
    negative_count = len(negative_indices)

    if positive_count == 0 or negative_count == 0:
        raise BootstrapValidationError(
            "Bootstrap segment must contain both classes."
        )

    roc_deltas = np.empty(
        replicates,
        dtype=np.float64,
    )

    ap_deltas = np.empty(
        replicates,
        dtype=np.float64,
    )

    for replicate in range(replicates):
        sampled_positive = rng.choice(
            positive_indices,
            size=positive_count,
            replace=True,
        )

        sampled_negative = rng.choice(
            negative_indices,
            size=negative_count,
            replace=True,
        )

        sampled_indices = np.concatenate(
            (
                sampled_positive,
                sampled_negative,
            )
        )

        sampled_labels = labels[sampled_indices]

        baseline_scores = baseline[sampled_indices]
        ablation_scores = ablation[sampled_indices]

        baseline_roc = roc_auc_score(
            sampled_labels,
            baseline_scores,
        )

        ablation_roc = roc_auc_score(
            sampled_labels,
            ablation_scores,
        )

        baseline_ap = average_precision_score(
            sampled_labels,
            baseline_scores,
        )

        ablation_ap = average_precision_score(
            sampled_labels,
            ablation_scores,
        )

        roc_deltas[replicate] = (
            ablation_roc - baseline_roc
        )

        ap_deltas[replicate] = (
            ablation_ap - baseline_ap
        )

        if (replicate + 1) % 100 == 0:
            LOG.info(
                "Bootstrap progress: %d/%d",
                replicate + 1,
                replicates,
            )

    def summarize(
        deltas: np.ndarray,
    ) -> dict[str, float]:
        lower, upper = np.percentile(
            deltas,
            [2.5, 97.5],
        )

        return {
            "median_delta": float(
                np.median(deltas)
            ),
            "mean_delta": float(
                np.mean(deltas)
            ),
            "ci_95_lower": float(lower),
            "ci_95_upper": float(upper),
            "fraction_ablation_better": float(
                np.mean(deltas > 0)
            ),
            "fraction_tied": float(
                np.mean(deltas == 0)
            ),
            "fraction_baseline_better": float(
                np.mean(deltas < 0)
            ),
        }

    return {
        "row_count": int(len(labels)),
        "fraud_count": int(positive_count),
        "non_fraud_count": int(negative_count),
        "fraud_prevalence": float(
            positive_count / len(labels)
        ),
        "bootstrap_replicates": replicates,
        "roc_auc_difference": summarize(roc_deltas),
        "average_precision_difference": summarize(ap_deltas),
    }


def main() -> None:
    configure_logging()

    execution_id = str(uuid.uuid4())

    output_dir = OUTPUT_ROOT / execution_id
    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    LOG.info(
        "Starting paired bootstrap evaluation: %s",
        execution_id,
    )

    labels = load_array(
        VALIDATION_LABELS_PATH,
        np.dtype("uint8"),
    )

    baseline = load_array(
        BASELINE_PREDICTIONS_PATH,
    )

    ablation = load_array(
        ABLATION_PREDICTIONS_PATH,
    )

    transaction_ids = load_array(
        VALIDATION_IDS_PATH,
        np.dtype("int64"),
    )

    validate_inputs(
        labels,
        baseline,
        ablation,
        transaction_ids,
    )

    LOG.info(
        "Validated %d predictions.",
        len(labels),
    )

    timestamps = recover_validation_timestamps(
        transaction_ids,
    )

    chronological_order = np.argsort(
        timestamps,
        kind="stable",
    )

    labels = np.asarray(
        labels[chronological_order],
        dtype=np.uint8,
    )

    baseline = np.asarray(
        baseline[chronological_order],
        dtype=np.float64,
    )

    ablation = np.asarray(
        ablation[chronological_order],
        dtype=np.float64,
    )

    timestamps = timestamps[chronological_order]

    if np.any(np.diff(timestamps) < 0):
        raise BootstrapValidationError(
            "Chronological ordering validation failed."
        )

    if len(labels) % WINDOW_COUNT != 0:
        raise BootstrapValidationError(
            "Validation rows cannot be divided into "
            "equal-sized windows."
        )

    rng = np.random.default_rng(RANDOM_SEED)

    results: dict[str, Any] = {
        "execution_id": execution_id,
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "baseline_evaluation_id": (
            BASELINE_EVALUATION_ID
        ),
        "ablation_evaluation_id": (
            ABLATION_EVALUATION_ID
        ),
        "bootstrap_replicates": (
            BOOTSTRAP_REPLICATES
        ),
        "random_seed": RANDOM_SEED,
        "method": (
            "paired_stratified_nonparametric_bootstrap"
        ),
        "difference_direction": (
            "card1_ablation_minus_baseline"
        ),
        "confidence_interval": (
            "percentile_95"
        ),
        "segments": {},
    }

    LOG.info(
        "Evaluating complete validation set."
    )

    results["segments"]["full_validation"] = (
        calculate_bootstrap_metrics(
            labels,
            baseline,
            ablation,
            BOOTSTRAP_REPLICATES,
            rng,
        )
    )

    window_size = len(labels) // WINDOW_COUNT

    for window_index in range(WINDOW_COUNT):
        start = window_index * window_size
        end = start + window_size

        segment_name = (
            f"window_{window_index + 1}"
        )

        LOG.info(
            "Evaluating %s: rows %d-%d",
            segment_name,
            start,
            end,
        )

        results["segments"][segment_name] = (
            calculate_bootstrap_metrics(
                labels[start:end],
                baseline[start:end],
                ablation[start:end],
                BOOTSTRAP_REPLICATES,
                rng,
            )
        )

        results["segments"][segment_name][
            "timestamp_min"
        ] = int(timestamps[start])

        results["segments"][segment_name][
            "timestamp_max"
        ] = int(timestamps[end - 1])

    output_path = (
        output_dir / "paired_bootstrap_results.json"
    )

    temporary_path = output_path.with_suffix(
        ".json.tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=2,
        )
        file.flush()

    temporary_path.replace(output_path)

    LOG.info(
        "BOOTSTRAP EVALUATION SUCCESS"
    )
    LOG.info(
        "Execution ID: %s",
        execution_id,
    )
    LOG.info(
        "Results: %s",
        output_path,
    )

    for segment_name, segment in (
        results["segments"].items()
    ):
        LOG.info(
            "%s | ROC delta median=%.6f "
            "CI=[%.6f, %.6f] | AP delta median=%.6f "
            "CI=[%.6f, %.6f]",
            segment_name,
            segment["roc_auc_difference"]["median_delta"],
            segment["roc_auc_difference"]["ci_95_lower"],
            segment["roc_auc_difference"]["ci_95_upper"],
            segment["average_precision_difference"]["median_delta"],
            segment["average_precision_difference"]["ci_95_lower"],
            segment["average_precision_difference"]["ci_95_upper"],
        )


if __name__ == "__main__":
    main()