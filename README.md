# RiskWeave AI

RiskWeave AI is a banking fraud detection and risk intelligence project. The repository contains one runnable end-to-end example today: a batch fraud machine learning service that takes IEEE-CIS transaction data through ETL, feature preparation, model training, validation, and prediction. Other service folders are engineering scaffolds; the larger real-time, RAG, and multi-agent architecture is planned work, not a deployed banking product.

## Start here

If you are reviewing or running this repository for the first time, follow this order:

1. Read this page for the project scope and repository map.
2. Read the [Fraud Detection ML Service guide](services/fraud_detection_ml_service/README.md) for setup, dataset placement, CLI commands, and generated outputs.
3. Follow the code path below from `cli.py` to `pipeline.py`, then into the stage packages.
4. Run the local dashboard or CLI after providing the dataset files.

## Run the fraud ML demo locally

The supported environment is Python **3.13** and [uv](https://docs.astral.sh/uv/). From the repository root:

```powershell
cd services/fraud_detection_ml_service
uv sync --frozen
uv run fraud-ml --help
uv run fraud-ml status
```

The IEEE-CIS dataset is not included in this repository. Obtain it through a source you are authorized to use. Put these files in `services/fraud_detection_ml_service/data/raw/ieee_cis/original/`:

```text
train_transaction.csv
train_identity.csv
test_transaction.csv
test_identity.csv
sample_submission.csv
```

Start the local browser interface:

```powershell
uv run fraud-ml-ui
```

Open <http://127.0.0.1:8765>, choose the dataset folder, set training rounds and prediction row limit, and start the pipeline. Leave the terminal open while it runs. The dashboard binds to your own computer and writes artifacts under the service's local `data/` directory.

If port `8765` is already in use, start the dashboard with `uv run fraud-ml-ui --port 8766` and open `http://127.0.0.1:8766` instead.

### What to do in the dashboard

1. In **Dataset folder**, enter the directory that contains all five CSV files listed above. You can enter an absolute path or a path relative to `services/fraud_detection_ml_service`. The data is read from that folder; the dashboard does not upload it.
2. Check the status beneath the form. It should say that all five required CSV files were found. If it reports missing files, correct the folder or filenames before starting.
3. Leave **Training rounds** at `1000` for the configured run. This is the LightGBM boosting-round limit, not the number of data rows or epochs. A smaller value can make a trial run shorter, but changes the model training run.
4. Leave **Prediction rows** at `1000` for a smoke sample. Set it to `0` to score every test transaction after training.
5. Click **Run ETL, model training, and prediction** once. The pipeline validates and joins the inputs, builds temporal features, trains and validates LightGBM, then writes the requested test predictions.
6. Keep the dashboard terminal open. Follow **Run output** for stage logs. On success, the page shows the predictions CSV path; other generated data and model artifacts are under `services/fraud_detection_ml_service/data/`.

The **What happens** card summarizes the four pipeline stages. A full run can take time and requires free disk space for processed data, matrices, and model artifacts. If the run fails, read the last lines in **Run output** and fix the reported input or resource problem before starting again.

You can run the same workflow without the dashboard:

```powershell
uv run fraud-ml pipeline
```

The pipeline performs ETL, feature extraction, training and validation, then scores a 1,000-row test sample. For all test rows, run `uv run fraud-ml predict --limit 0` after training. Each command has `--help` for its options.

### Pipeline flow

```text
Five IEEE-CIS CSV files
        |
        v
ETL: validate, join, write Parquet, record a run manifest
        |
        v
Features: chronological train / validation / holdout split
        |
        v
Train: fit LightGBM on training rows; evaluate on validation rows
        |
        v
Predict: score a test sample and write a CSV
```

The holdout is reserved for one final evaluation. Pick a threshold from validation results before running `uv run python -m fraud_detection_ml_service.holdout --threshold <value>`. The command refuses a second evaluation for the same model. Do not tune a threshold against holdout results. See the service guide for the current validation-based threshold rationale.

## What is implemented

The fraud ML service currently includes:

- CSV input checks, transaction and identity joins, Parquet output, and ETL execution records.
- Dataset profiling and missingness / distribution analysis.
- Chronological feature splits, categorical vocabulary handling, and model feature contracts.
- LightGBM training, validation metrics, threshold analysis, checkpoints, and run manifests.
- Batch inference with feature-order and vocabulary checks.
- One-time holdout evaluation at a threshold selected from validation.
- A local dashboard, command-line interface, and focused automated tests.

The broader platform structure describes intended future capabilities. The repository does not yet provide a production real-time decision API, a complete RAG application, deployed multi-agent workflows, hosted dashboard, or a production banking integration. The service folders for those areas are currently scaffolds. No performance, compliance, or production-readiness claim is made here.

## Code tour

| Start here | Responsibility |
|---|---|
| `services/fraud_detection_ml_service/src/fraud_detection_ml_service/cli.py` | Parses `fraud-ml` commands and dispatches to the service workflows. |
| `services/fraud_detection_ml_service/src/fraud_detection_ml_service/ui.py` | Serves the local browser dashboard and starts the existing pipeline. |
| `services/fraud_detection_ml_service/src/fraud_detection_ml_service/pipeline.py` | Provides workflow functions for ETL, EDA, feature extraction, training, and prediction. |
| `services/fraud_detection_ml_service/src/fraud_detection_ml_service/config.py` | Resolves the service root and standard local data paths. |
| `services/fraud_detection_ml_service/src/fraud_detection_ml_service/etl/` | Reads, validates, joins, and writes the source data. |
| `services/fraud_detection_ml_service/src/fraud_detection_ml_service/eda/` | Profiles successful ETL outputs. |
| `services/fraud_detection_ml_service/src/fraud_detection_ml_service/modeling/` | Feature construction, temporal splits, LightGBM training, evaluation, and inference. |
| `services/fraud_detection_ml_service/src/fraud_detection_ml_service/holdout.py` | Performs the single final holdout evaluation. |
| `services/fraud_detection_ml_service/tests/test_core.py` | Checks temporal vocabulary leakage, holdout metrics, and training / inference contracts. |

A useful reading path is `cli.py` → `pipeline.py` → the stage module. This shows where user input ends and the data / model implementation begins.

## Repository map

```text
RiskWeaveAI/
├── .github/workflows/             CI checks for the fraud ML service
├── docs/engineering/              Development, dependency, and container standards
├── services/
│   ├── fraud_detection_ml_service/ Runnable batch ML service and its guide
│   ├── core_application_service/  Application service scaffold
│   ├── multi_agent_orchestrator_service/ Agent workflow scaffold
│   ├── rag_service/               Retrieval service scaffold
│   └── risk_intelligence_service/ Risk intelligence scaffold
├── CONTRIBUTING.md                Branch, review, and contribution guidance
└── README.md                      Project overview and reviewer entry point
```

Each service owns its dependencies and lockfile. There is no root Python environment; install and run the fraud ML service from its own directory.

## Data, configuration, and reproducibility

- Source data, processed datasets, models, prediction outputs, and temporary files are local and ignored by Git.
- Do not commit datasets, customer data, model binaries, generated matrices, credentials, or `.env` files.
- Use `--raw-dir` to point ETL or the full pipeline to another dataset directory.
- Use `--service-root` or `FRAUD_ML_HOME` to choose a service data root when running from another location.
- Run IDs and artifact paths are stored in execution manifests; commands discover the newest successful run by default.
- `pyproject.toml` declares runtime dependencies; `uv.lock` pins the environment used by `uv sync --frozen`.

## Checks

From `services/fraud_detection_ml_service`:

```powershell
uv run python -m compileall -q src tests
uv run fraud-ml --help
uv run fraud-ml-ui --help
uv run python -m unittest discover -s tests -v
```

GitHub Actions runs these service checks when relevant service files change. The tests do not need the IEEE-CIS dataset. Running the full ETL and model pipeline does.

## Contributing

Use the branch and pull request workflow in [CONTRIBUTING.md](CONTRIBUTING.md). Keep changes within the owning service, update its guide when commands or configuration change, and describe which checks you ran. Treat architecture items as planned until there is code and validation evidence for them.

## Engineering direction

The longer-term design is a modular platform spanning transaction risk scoring and investigation intelligence. Current engineering standards and container guidance are in [`docs/engineering/`](docs/engineering/). Those documents describe direction and standards; they do not imply that each planned platform capability is implemented.
