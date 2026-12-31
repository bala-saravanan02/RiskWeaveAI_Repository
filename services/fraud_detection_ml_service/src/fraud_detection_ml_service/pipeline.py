from __future__ import annotations

import csv
import json
from pathlib import Path

import duckdb

from fraud_detection_ml_service.config import ServicePaths
from fraud_detection_ml_service.eda.manifest_reader import ETLManifestReader
from fraud_detection_ml_service.eda.models import EDAConfig
from fraud_detection_ml_service.eda.workflow import EDAWorkflow
from fraud_detection_ml_service.etl.models import ETLConfig, ETLInputFiles
from fraud_detection_ml_service.etl.workflow import ETLWorkflow
from fraud_detection_ml_service.modeling.feature_contract import (
    IEEE_CIS_FEATURE_CONTRACT,
)
from fraud_detection_ml_service.modeling.feature_extractor import (
    TemporalFeatureExtractor,
)
from fraud_detection_ml_service.modeling.inference import InferenceEngine
from fraud_detection_ml_service.modeling.models import (
    FeatureExtractionArtifacts,
    FeatureExtractionConfig,
    FeaturePartitionArtifacts,
    ModelTrainingConfig,
    TemporalSplitConfig,
)
from fraud_detection_ml_service.modeling.temporal_split import (
    TemporalSplitValidator,
)
from fraud_detection_ml_service.modeling.workflow import (
    LightGBMBaselineWorkflow,
)
from fraud_detection_ml_service.runs import (
    resolve_etl_execution_id,
    resolve_model_directory,
)


DATASET_ID = "ieee_cis_fraud_detection"
SPLIT_VERSION = "temporal_70_10_20"
DEFAULT_TRAINING_CUTOFF = 10_437_996
DEFAULT_VALIDATION_CUTOFF = 12_192_842


def run_etl(
    paths: ServicePaths,
    *,
    raw_directory: Path | None = None,
    memory_limit: str = "2GB",
    threads: int = 2,
) -> str:
    """Run ETL and return its successful execution ID."""

    raw = (raw_directory or paths.raw).expanduser().resolve()
    filenames = {
        "train_transactions": "train_transaction.csv",
        "train_identities": "train_identity.csv",
        "test_transactions": "test_transaction.csv",
        "test_identities": "test_identity.csv",
        "sample_submission": "sample_submission.csv",
    }
    missing = [raw / name for name in filenames.values() if not (raw / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing IEEE-CIS source files:\n"
            + "\n".join(str(path) for path in missing)
            + "\nSee the service README for dataset placement instructions."
        )

    report = ETLWorkflow().execute(
        ETLConfig(
            dataset_id=DATASET_ID,
            inputs=ETLInputFiles(
                **{key: raw / filename for key, filename in filenames.items()}
            ),
            output_directory=paths.processed,
            memory_limit=memory_limit,
            threads=threads,
        )
    )
    print(f"ETL status: {report.status.value}")
    print(f"ETL execution: {report.execution_id}")
    for stage in report.stages:
        print(f"{stage.stage.value}: {stage.status.value} ({stage.duration_seconds:.1f}s)")
    if report.error_message:
        raise RuntimeError(report.error_message)
    return report.execution_id


def run_eda(paths: ServicePaths, etl_execution_id: str | None = None) -> str:
    execution_id = resolve_etl_execution_id(paths.processed, etl_execution_id)
    report = EDAWorkflow().run(
        EDAConfig(
            dataset_id=DATASET_ID,
            source_etl_execution_id=execution_id,
            etl_output_directory=paths.processed,
            output_directory=paths.analysis,
        )
    )
    print(f"EDA status: {report.status.value}")
    print(f"EDA execution: {report.execution_id}")
    print(f"Source ETL execution: {execution_id}")
    if report.error_message:
        raise RuntimeError(report.error_message)
    return report.execution_id


def run_features(
    paths: ServicePaths,
    etl_execution_id: str | None = None,
    *,
    training_cutoff: int = DEFAULT_TRAINING_CUTOFF,
    validation_cutoff: int = DEFAULT_VALIDATION_CUTOFF,
    overwrite: bool = False,
) -> FeatureExtractionArtifacts:
    execution_id = resolve_etl_execution_id(paths.processed, etl_execution_id)
    artifacts = ETLManifestReader().read(
        manifest_path=(paths.processed / "_executions" / f"{execution_id}.json").resolve(),
        expected_execution_id=execution_id,
        expected_dataset_id=DATASET_ID,
    )
    split = TemporalSplitValidator().validate(
        artifacts=artifacts,
        config=TemporalSplitConfig(
            dataset_id=DATASET_ID,
            source_etl_execution_id=execution_id,
            training_cutoff_transaction_dt=training_cutoff,
            validation_cutoff_transaction_dt=validation_cutoff,
        ),
    )
    output_directory = paths.features / execution_id / SPLIT_VERSION
    result = TemporalFeatureExtractor().extract(
        artifacts=artifacts,
        config=FeatureExtractionConfig(
            output_directory=output_directory.resolve(),
            overwrite=overwrite,
        ),
        split_report=split,
    )
    print(f"Feature extraction: PASS ({split.total_row_count:,} rows)")
    print(f"ETL execution: {execution_id}")
    print(f"Output: {output_directory}")
    return result


def _load_feature_artifacts(
    feature_root: Path,
    etl_execution_id: str,
) -> FeatureExtractionArtifacts:
    split_report_path = feature_root / "temporal_split_report.json"
    if not split_report_path.is_file():
        raise FileNotFoundError(
            f"Feature split report is missing: {split_report_path}. "
            "Run `fraud-ml features` first."
        )
    payload = json.loads(split_report_path.read_text(encoding="utf-8"))
    if payload.get("source_etl_execution_id") != etl_execution_id:
        raise ValueError("Feature artifacts do not match the selected ETL execution.")
    if payload.get("dataset_id") != DATASET_ID:
        raise ValueError("Feature artifacts belong to a different dataset.")
    partitions: dict[str, FeaturePartitionArtifacts] = {}
    for name in ("training", "validation", "holdout"):
        record = payload["partitions"][name]
        partitions[name] = FeaturePartitionArtifacts(
            numeric_features_path=feature_root / f"{name}_numeric.npy",
            categorical_features_path=feature_root / f"{name}_categorical.npy",
            labels_path=feature_root / f"{name}_labels.npy",
            transaction_ids_path=feature_root / f"{name}_transaction_ids.npy",
            row_count=int(record["row_count"]),
            numeric_feature_count=IEEE_CIS_FEATURE_CONTRACT.numeric_feature_count,
            categorical_feature_count=IEEE_CIS_FEATURE_CONTRACT.categorical_feature_count,
        )
    return FeatureExtractionArtifacts(
        training=partitions["training"],
        validation=partitions["validation"],
        holdout=partitions["holdout"],
        category_vocabulary_path=feature_root / "category_vocabularies.json",
        numeric_feature_names=IEEE_CIS_FEATURE_CONTRACT.numeric_features,
        categorical_feature_names=IEEE_CIS_FEATURE_CONTRACT.categorical_features,
        source_etl_execution_id=etl_execution_id,
        training_cutoff_transaction_dt=int(payload["training_cutoff_transaction_dt"]),
        validation_cutoff_transaction_dt=int(payload["validation_cutoff_transaction_dt"]),
        split_version=SPLIT_VERSION,
    )


def run_train(
    paths: ServicePaths,
    etl_execution_id: str | None = None,
    *,
    num_boost_round: int = 1000,
    threads: int = 1,
) -> str:
    execution_id = resolve_etl_execution_id(paths.processed, etl_execution_id)
    feature_root = paths.features / execution_id / SPLIT_VERSION
    artifacts = _load_feature_artifacts(feature_root, execution_id)
    report = LightGBMBaselineWorkflow(
        config=ModelTrainingConfig(
            output_directory=paths.models / "lightgbm_baseline_temporal_70_10_20",
            num_boost_round=num_boost_round,
            num_threads=threads,
        ),
        artifacts=artifacts,
    ).run()
    print(f"Training execution: {report.execution_id}")
    print(f"Best iteration: {report.best_iteration}")
    print(f"Validation ROC AUC: {report.validation_metrics.roc_auc:.6f}")
    print(f"Validation average precision: {report.validation_metrics.average_precision:.6f}")
    return report.execution_id


def run_predict(
    paths: ServicePaths,
    *,
    model_execution_id: str | None = None,
    etl_execution_id: str | None = None,
    limit: int = 1_000,
) -> Path:
    if limit < 0:
        raise ValueError("limit cannot be negative; use zero for all rows.")
    source_id = resolve_etl_execution_id(paths.processed, etl_execution_id)
    source = ETLManifestReader().read(
        manifest_path=(paths.processed / "_executions" / f"{source_id}.json").resolve(),
        expected_execution_id=source_id,
        expected_dataset_id=DATASET_ID,
    )
    model_root = paths.models / "lightgbm_baseline_temporal_70_10_20"
    model_directory = resolve_model_directory(model_root, model_execution_id)
    vocabulary = model_directory / "category_vocabularies.json"
    if not vocabulary.is_file():
        vocabulary = paths.features / source_id / SPLIT_VERSION / "category_vocabularies.json"
    engine = InferenceEngine.load(model_directory, vocabulary_path=vocabulary)

    paths.predictions.mkdir(parents=True, exist_ok=True)
    output_path = paths.predictions / f"{model_directory.name}_test_scores.csv"
    connection = duckdb.connect(":memory:")
    connection.execute("SET memory_limit = '512MB'")
    connection.execute("SET threads = 1")
    query = "SELECT * FROM read_parquet(?)"
    parameters: list[object] = [source.test_features.path.as_posix()]
    if limit:
        query += " LIMIT ?"
        parameters.append(limit)
    try:
        cursor = connection.execute(query, parameters)
        columns = [column[0] for column in cursor.description]
        row_count = 0
        with output_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("TransactionID", "fraud_score"))
            while batch := cursor.fetchmany(2048):
                records = [dict(zip(columns, row, strict=True)) for row in batch]
                result = engine.score_batch(records)
                writer.writerows(zip(result.transaction_ids, result.fraud_scores, strict=True))
                row_count += result.diagnostics.row_count
    finally:
        connection.close()

    expected = min(limit, source.test_features.row_count) if limit else source.test_features.row_count
    if row_count != expected:
        output_path.unlink(missing_ok=True)
        raise RuntimeError(f"Expected {expected} predictions; wrote {row_count}.")
    print(f"Predicted rows: {row_count:,}")
    print(f"Model execution: {model_directory.name}")
    print(f"ETL execution: {source_id}")
    print(f"Output: {output_path}")
    return output_path
