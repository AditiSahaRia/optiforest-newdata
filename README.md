# OptIForest-NewData

Constructed and processed datasets for COMP8240 final report (OptIForest replication).

## Quick Start
```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas scikit-learn
python scripts/make_iris_anomaly.py
# For Credit Card Fraud (Kaggle), place raw creditcard.csv here:
# data/external/creditcard.csv
python scripts/preprocess_creditcard.py

