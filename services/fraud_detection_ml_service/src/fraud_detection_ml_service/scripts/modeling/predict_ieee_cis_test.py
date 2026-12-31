from __future__ import annotations

import csv
import os
from pathlib import Path

import duckdb

from fraud_detection_ml_service.eda.manifest_reader import (
    ETLManifestReader,
)
from fraud_detection_ml_service.modeling.inference import (
    InferenceEngine,
)


DATASET_ID = "ieee_cis_fraud_detection"
DEFAULT_ETL_EXECUTION_ID = "edf8e90b-2f02-4f96-ac4d-b94c1e5d7e08"
DEFAULT_MODEL_EXECUTION_ID = "50215954-3c82-4250-bda0-11f4916d577d"
DEFAULT_PREDICTION_LIMIT = 1_000


def main() -> int:
    project_root = Path(__file__).resolve().parents[4]
    etl_execution_id = os.environ.get(
        "FRAUD_ETL_EXECUTION_ID",
        DEFAULT_ETL_EXECUTION_ID,
    )
    model_execution_id = os.environ.get(
        "FRAUD_MODEL_EXECUTION_ID",
        DEFAULT_MODEL_EXECUTION_ID,
    )
    prediction_limit = int(
        os.environ.get(
            "FRAUD_PREDICTION_LIMIT",
            str(DEFAULT_PREDICTION_LIMIT),
        )
    )
    if prediction_limit < 0:
        raise ValueError("FRAUD_PREDICTION_LIMIT cannot be negative.")

    etl_root = project_root / "data" / "processed" / "ieee_cis"
    manifest_path = (
        etl_root / "_executions" / f"{etl_execution_id}.json"
    )
    artifacts = ETLManifestReader().read(
        manifest_path=manifest_path.resolve(),
        expected_execution_id=etl_execution_id,
        expected_dataset_id=DATASET_ID,
    )

    model_root = (
        project_root
        / "data"
        / "models"
        / "ieee_cis"
        / "lightgbm_baseline_temporal_70_10_20"
    )
    if model_execution_id == "latest":
        candidates = sorted(
            (
                path
                for path in model_root.iterdir()
                if path.is_dir()
                and (path / "model" / "lightgbm_model.txt").is_file()
                and (path / "category_vocabularies.json").is_file()
            ),
            key=lambda path: path.stat().st_mtime,
        )
        if not candidates:
            raise FileNotFoundError(
                "No inference-ready model execution was found."
            )
        model_directory = candidates[-1]
        model_execution_id = model_directory.name
    else:
        model_directory = model_root / model_execution_id
    vocabulary_path = (
        project_root
        / "data"
        / "processed"
        / "ieee_cis"
        / "model_features"
        / etl_execution_id
        / "temporal_70_10_20"
        / "category_vocabularies.json"
    )
    if not vocabulary_path.is_file():
        vocabulary_path = model_directory / "category_vocabularies.json"

    engine = InferenceEngine.load(
        model_directory,
        vocabulary_path=vocabulary_path,
    )

    output_directory = project_root / "data" / "predictions" / "ieee_cis"
    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / f"{model_execution_id}_test_scores.csv"

    connection = duckdb.connect(":memory:")
    try:
        connection.execute("SET memory_limit = '512MB'")
        connection.execute("SET threads = 1")
        connection.execute("SET preserve_insertion_order = true")
        query = "SELECT * FROM read_parquet(?)"
        if prediction_limit:
            query += " LIMIT ?"
        parameters = [artifacts.test_features.path.as_posix()]
        if prediction_limit:
            parameters.append(prediction_limit)
        cursor = connection.execute(query, parameters)
        columns = [description[0] for description in cursor.description]
        total_rows = 0

        with output_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as output_file:
            writer = csv.writer(output_file)
            writer.writerow(("TransactionID", "fraud_score"))

            while rows := cursor.fetchmany(2048):
                records = [dict(zip(columns, row, strict=True)) for row in rows]
                result = engine.score_batch(records)
                writer.writerows(
                    zip(
                        result.transaction_ids.tolist(),
                        result.fraud_scores.tolist(),
                        strict=True,
                    )
                )
                total_rows += result.diagnostics.row_count

    finally:
        connection.close()

    expected_rows = (
        min(prediction_limit, artifacts.test_features.row_count)
        if prediction_limit
        else artifacts.test_features.row_count
    )
    if total_rows != expected_rows:
        output_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Prediction row count does not match the verified ETL test artifact."
        )

    print(f"Predicted rows: {total_rows:,}")
    print(
        "Prediction scope: "
        + ("full test set" if prediction_limit == 0 else "smoke sample")
    )
    print(f"Model execution: {model_execution_id}")
    print(f"ETL execution: {etl_execution_id}")
    print(f"Output: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
