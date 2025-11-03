# OptIForest New Data — Dataset Card

## 1. Datasets
### A) Iris-Anomaly (constructed)
- Base: UCI Iris (ID 53)
- Size: 165 rows, 4 features; anomalies: 15 (9.1%)
- Construction: feature swapping, ±5σ outlier injection, hybrid concatenation
- Labels: `Class` (0 = normal, 1 = anomaly)
- Files: `data/processed/iris_anomaly.csv`, `metadata/iris_anomaly_meta.json`
- Reproduce: `python scripts/make_iris_anomaly.py`

### B) Credit Card Fraud (processed)
- Source: Kaggle (ULB ML Group): creditcard.csv (not included)
- Split: stratified 80/20 (train/test)
- Transforms: `Amount -> log1p + standardize`, `Time -> standardize`
- Files: `data/processed/ccf_train.csv`, `data/processed/ccf_test.csv`, `metadata/creditcard_meta.json`
- Reproduce: place raw `creditcard.csv` in `data/external/`, then run:
  `python scripts/preprocess_creditcard.py`

## 2. Licensing & Use
- Iris-Anomaly (constructed) and scripts: MIT license (see `LICENSE`).
- Credit Card Fraud raw file is owned by ULB ML Group (Kaggle). Do **not** redistribute raw CSV.
  This repo provides scripts/metadata to reproduce processed splits locally.

## 3. Provenance & Metadata
- Each dataset has a JSON metadata file under `metadata/` with rows, features, anomaly ratio, seed, and transforms.

## 4. How to Verify
- Check row counts / anomaly ratio:
  - Iris-Anomaly: 165 rows; `Class==1` count ≈ 15
  - Credit Card Fraud: see `metadata/creditcard_meta.json` (train/test sizes)
