# Mini Production ML System — Credit Card Fraud Detection

End-to-end fraud detection system: leak-free preprocessing, a baseline and a LightGBM model,
serialized artifacts, a FastAPI service, a batch scoring CLI, latency/throughput benchmarks and a
drift-monitoring module.

- **Problem:** binary classification of credit card transactions (Option B, Financial Transaction Fraud Detection).
- **Data:** [Credit Card Fraud Detection (ULB / Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — 284,807 transactions, 492 frauds (0.17%).
- **Serving:** online REST API (`/health`, `/predict`) and batch CLI (`predict_batch.py`).

## Results (held-out test set, 42,559 transactions, 71 frauds)

| Model | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| Predict all legitimate | 0.002 | 0.000 | 0.000 | 0.000 |
| Logistic regression (baseline, tuned threshold) | 0.680 | 0.797 | 0.775 | 0.786 |
| **LightGBM (tuned threshold)** | **0.812** | **0.887** | **0.775** | **0.827** |

| Runtime (2 vCPU sandbox) | Result |
|---|---|
| API latency, sequential (p50 / p95 / p99) | 8.1 / 10.9 / 12.9 ms |
| API throughput, single process | ~115 requests/sec |
| Batch scoring, in memory | ~100,000 records/sec |
| Batch CLI, end to end (42,559 rows) | ~23,000 records/sec |

## Setup

Python 3.13 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Get the data

```bash
python scripts/fetch_data.py       # downloads data/creditcard.csv using kagglehub
```

Kaggle needs credentials the first time (see the kagglehub docs). Alternatively, download
`creditcard.csv` manually and place it at `data/creditcard.csv`.

## 2. Train

```bash
python -m src.train
```

This cleans the data, makes a stratified 70/15/15 split, fits the preprocessor on the training
set only, trains the baseline and LightGBM, tunes the threshold on the validation set,
evaluates once on the test set, and writes everything to `artifacts/` and `reports/`.
It takes about 3 minutes on 2 CPU cores.

Optional checks:

```bash
python -m src.evaluate             # re-evaluate the saved model on the test split
python -m src.temporal_check       # performance on a time-ordered split
python -m src.drift                # PSI / KS drift demo (3 scenarios)
```

## 3. Run the tests

```bash
python -m pytest -q
```

## 4. Online API

```bash
uvicorn serving.app:app --port 8000
```

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d @serving/sample_request.json
```

Example response:

```json
{"transaction_id": "248688", "fraud_probability": 0.9732, "is_fraud": true,
 "threshold": 0.444, "model_version": "1.0.0", "model_used": "lightgbm",
 "fallback_used": false, "warnings": []}
```

Malformed payloads (missing field, string, null, NaN, negative amount, unknown field) return
HTTP `422` with a short error list. Interactive docs are at `http://localhost:8000/docs`.

## 5. Batch scoring

```bash
python -m serving.predict_batch --input data/sample_batch.csv --output predictions.csv
```

Input: a CSV with `V1`–`V28` and `Amount` (and optionally `transaction_id`).
Output columns: `record_id, fraud_probability, is_fraud, status, model_used`.
Rows with missing, infinite or invalid values are written with `status = invalid_input` and are
not scored. `data/sample_batch.csv` contains two such rows on purpose.

## 6. Benchmarks and robustness checks

```bash
python -m serving.benchmark          # latency percentiles and throughput -> reports/benchmark_results.json
python -m serving.robustness_check   # edge cases and failure handling   -> reports/robustness_results.json
```

## Project structure

```
README.md
requirements.txt
data/                  dataset (not committed) and sample_batch.csv
artifacts/             preprocessor.joblib, model.joblib, baseline_model.joblib,
                       model_meta.json, drift_reference.joblib
src/
  config.py            paths and constants
  data_pipeline.py     cleaning, stratified split, preprocessing pipeline
  train.py             baseline, LightGBM search, threshold tuning, artifact export
  evaluate.py          metrics and plots
  drift.py             PSI and KS drift metrics + demo
  temporal_check.py    time-ordered split sanity check
serving/
  app.py               FastAPI service
  schemas.py           Pydantic request/response schemas
  inference.py         scoring logic shared by API and batch (with fallback)
  predict_batch.py     batch scoring CLI
  benchmark.py         latency / throughput profiling
  robustness_check.py  edge-case checks
tests/                 schema and inference-integrity tests
notebooks/             exploratory data analysis
reports/               metrics, benchmark, drift and robustness results, figures
```

## Design notes

- **No leakage:** the split happens before any fitting. The `Amount` log-transform and scaler are
  fitted on the training set only and only applied to validation, test and inference data.
  A test checks that the saved scaler matches the training data.
- **Imbalance:** stratified splits, PR-AUC for model selection, and a decision threshold tuned on the
  validation set. Class weights were tried (`reports/tuning_results.json`) and did not improve PR-AUC,
  so the final model is unweighted. No oversampling is used.
- **Fallback:** if LightGBM fails at scoring time the logistic regression baseline takes over
  (`fallback_used: true`). If both fail the API returns HTTP 503 with a clear message.
- **Time is not used as a feature:** it is seconds since the first transaction in the dataset.

## Limitations

- The dataset covers only two days and has 492 frauds, so test metrics have wide uncertainty
  (71 frauds in the test set).
- A time-ordered split gives a lower PR-AUC (0.747) than the random split (0.812), so the headline
  numbers are probably optimistic for future data.
- Features are anonymised PCA outputs, so feature drift can be monitored but not explained.
- Latency numbers come from a 2 vCPU sandbox where the load generator shares the CPU with the server.
