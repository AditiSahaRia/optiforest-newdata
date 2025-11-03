#!/usr/bin/env python3
import os, json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RNG_SEED = 48795291

def main():
    raw = "data/external/creditcard.csv"
    if not os.path.exists(raw):
        raise FileNotFoundError("Place Kaggle creditcard.csv in data/external/creditcard.csv")

    df = pd.read_csv(raw)
    # Basic checks
    assert "Class" in df.columns
    assert "Amount" in df.columns and "Time" in df.columns

    # Log1p transform Amount, scale Time and Amount on train only
    X = df.drop(columns=["Class"])
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RNG_SEED, stratify=y
    )

    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train["Amount_log1p"] = np.log1p(X_train["Amount"])
    X_test["Amount_log1p"]  = np.log1p(X_test["Amount"])

    scaler = StandardScaler()
    X_train[["Time", "Amount_log1p"]] = scaler.fit_transform(X_train[["Time", "Amount_log1p"]])
    X_test[["Time", "Amount_log1p"]]  = scaler.transform(X_test[["Time", "Amount_log1p"]])

    # Drop original Amount (keep PCA V1..V28 intact)
    X_train = X_train.drop(columns=["Amount"])
    X_test  = X_test.drop(columns=["Amount"])

    train = X_train.copy(); train["Class"] = y_train.values
    test  = X_test.copy();  test["Class"]  = y_test.values

    os.makedirs("data/processed", exist_ok=True)
    train.to_csv("data/processed/ccf_train.csv", index=False)
    test.to_csv("data/processed/ccf_test.csv", index=False)

    meta = {
        "name": "Credit Card Fraud (processed)",
        "source": "Kaggle (ULB ML Group)",
        "rows_train": int(train.shape[0]),
        "rows_test": int(test.shape[0]),
        "features_out": int(train.drop(columns=['Class']).shape[1]),
        "transformations": ["Amount -> log1p + standardize", "Time -> standardize"],
        "note": "Raw creditcard.csv not included due to licensing; script-only reproduction."
    }
    with open("metadata/creditcard_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("Wrote data/processed/ccf_train.csv, ccf_test.csv and metadata/creditcard_meta.json")

if __name__ == "__main__":
    main()