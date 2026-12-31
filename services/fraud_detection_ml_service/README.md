# Fraud Detection ML Service

This service takes transaction and identity CSV files through validation, feature preparation, model training, evaluation, and fraud scoring. The supported starting point is the `fraud-ml` command. Generated datasets, models, and predictions stay under the service's local `data/` directory and are excluded from Git.

## Start here

If you are browsing the full repository, begin with the [repository map](../../README.md#5-repository-structure), then return here for the runnable fraud ML service guide.

From the repository root, enter this service:

```powershell
cd services/fraud_detection_ml_service
```

Install Python 3.13 and [uv](https://docs.astral.sh/uv/), then create the local environment from the committed lockfile:

```powershell
uv sync --frozen
```

Check the CLI and local inputs:

```powershell
uv run fraud-ml --help
uv run fraud-ml status
```

## Dataset setup

The ETL input is the IEEE-CIS Fraud Detection dataset. Obtain the files through a source you are authorized to use; this repository does not include the dataset. Place the five CSV files in:

```text
services/fraud_detection_ml_service/data/raw/ieee_cis/original/
```

Required filenames:

```text
train_transaction.csv
train_identity.csv
test_transaction.csv
test_identity.csv
sample_submission.csv
```

You can use a different directory with `--raw-dir` when running ETL.

## Run the pipeline

Run each stage in order. The service discovers the newest successful ETL run and newest completed model by default. You do not need to copy execution IDs into source code.

```powershell
uv run fraud-ml etl
uv run fraud-ml eda
uv run fraud-ml features
uv run fraud-ml train
uv run fraud-ml predict
```

To run ETL, feature extraction, training, and a prediction smoke sample in one command:

```powershell
uv run fraud-ml pipeline
```

The pipeline command accepts the corresponding input, memory, thread, boosting-round, split-cutoff, and prediction-limit options. It stops at the first failed stage and prints each generated execution ID as it progresses.

`predict` defaults to a 1,000-row smoke run. Score every test row with:

```powershell
uv run fraud-ml predict --limit 0
```

Each stage accepts `--help`. Use `--etl-id` or `--model-id` only when you want a specific prior execution. Use `--service-root` if you are running the installed CLI from another directory.

### What the commands do

| Command | Work | Main output |
|---|---|---|
| `status` | Shows missing inputs and available ETL, feature, and model runs | Terminal summary |
| `pipeline` | Runs ETL, feature extraction, training, and smoke prediction in order | All outputs listed below |
| `etl` | Validates CSV schemas, joins identity data, checks row and target integrity, writes Parquet, and records hashes | `data/processed/ieee_cis/<etl-id>/` |
| `eda` | Verifies ETL artifacts and writes dataset profiles and analysis reports | `data/analysis/ieee_cis/` |
| `features` | Validates a chronological 70/10/20 split and builds numeric/categorical arrays and vocabularies | `data/processed/ieee_cis/model_features/<etl-id>/temporal_70_10_20/` |
| `train` | Builds LightGBM matrices, trains on training data, evaluates on validation data, and reserves holdout data | `data/models/ieee_cis/lightgbm_baseline_temporal_70_10_20/<model-id>/` |
| `predict` | Loads a completed model and scores test rows in batches | `data/predictions/ieee_cis/<model-id>_test_scores.csv` |

The default temporal cutoffs are IEEE-CIS-specific and can be changed with `features --training-cutoff` and `features --validation-cutoff`. The split row counts are calculated from the manifest, not assumed in code.

## Repository map

```text
src/fraud_detection_ml_service/
├── cli.py                 User-facing commands and argument parsing
├── config.py              Service-root and local data paths
├── runs.py                Successful-run discovery and ID validation
├── pipeline.py            Stage orchestration and artifact hand-off
├── etl/                   CSV extraction, validation, joins, Parquet, manifests
├── eda/                   ETL manifest verification and dataset profiling
├── modeling/              Feature contract, temporal split, training, inference,
│                          evaluation, promotion, and drift analysis
└── scripts/               Focused analysis and legacy stage entry points
```

Start reading code at `cli.py`, follow command dispatch into `pipeline.py`, then inspect the implementation under the stage package (`etl/`, `eda/`, or `modeling/`). This keeps user commands separate from data and model logic.

## Local data layout

```text
data/
├── raw/ieee_cis/original/                     supplied CSV files
├── processed/ieee_cis/                        immutable ETL runs and manifests
│   ├── _executions/                           ETL run records
│   └── model_features/<etl-id>/temporal_70_10_20/
├── models/ieee_cis/                           versioned training executions
├── predictions/ieee_cis/                      prediction CSV files
└── analysis/ieee_cis/                         EDA reports
```

`data/`, virtual environments, caches, and `backups/` are ignored by Git. Do not add source datasets, credentials, customer data, model binaries, or generated matrices to commits.

## Configuration

The main commands accept explicit paths and values through CLI arguments. Relevant options include `--service-root`, `etl --raw-dir`, `etl --memory-limit`, `etl --threads`, `features --training-cutoff`, `features --validation-cutoff`, `train --rounds`, `train --threads`, and `predict --limit`. Set `FRAUD_ML_HOME` when you want a default service root from another working directory.

Run-specific IDs are stored in generated manifests. Commands resolve the newest successful run unless an ID is provided. This makes a fresh local run independent of IDs from another laptop.

## Optional analysis scripts

The scripts under `scripts/modeling/` include temporal drift, threshold stability, ablation, and paired-bootstrap investigations. They are analysis tools, not the first-run path. Use the main CLI to generate local ETL, feature, and model artifacts first, then select an analysis script and provide the run IDs it needs through the `FRAUD_ETL_EXECUTION_ID`, `FRAUD_TRAINING_EXECUTION_ID`, `FRAUD_EVALUATION_EXECUTION_ID`, `FRAUD_MATRIX_EXECUTION_ID`, `FRAUD_BASELINE_EVALUATION_ID`, or `FRAUD_ABLATION_EVALUATION_ID` environment variables. These scripts read files from the service directory, regardless of the current working directory.

## Troubleshooting

- `status` reports missing CSVs: confirm the folder and filenames in Dataset setup.
- `features` reports an existing output: use `features --overwrite` only when you intend to replace that feature execution.
- `train` reports missing feature metadata: run `features` successfully first.
- `predict` reports no completed model: run `train` first.
- A run fails during artifact writing: check free disk space and write permission on the service's `data/` directory.

Python 3.13 and `uv sync --frozen` are the supported development setup. Runtime requirements and exact locked package versions are defined in `pyproject.toml` and `uv.lock`.
