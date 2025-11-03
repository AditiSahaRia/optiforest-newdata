#!/usr/bin/env python3
import json, os
import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.preprocessing import StandardScaler

RNG_SEED = 48795291
ANOM_RATIO = 0.091  # ~9.1% (15/165)
OUTLIER_STD = 5.0

def main():
    rng = np.random.default_rng(RNG_SEED)
    iris = datasets.load_iris(as_frame=True)
    X = iris.data.copy()  # sepal length/width, petal length/width
    y_species = pd.Series(iris.target, name="species")

    # Standardize for clean, numeric features (no DR)
    scaler = StandardScaler()
    Xz = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    # Start with 150 normals
    df = Xz.copy()
    df["Class"] = 0

    # Create 15 anomalies: 5 swap, 5 outlier, 5 hybrid
    n_anom_each = 5

    # 1) Feature swapping across species
    idx_a = rng.choice(df.index, size=n_anom_each, replace=False)
    idx_b = rng.choice(df.index, size=n_anom_each, replace=False)
    swap = df.loc[idx_a, ["sepal length (cm)", "sepal width (cm)"]].to_numpy()
    df_swapped = df.loc[idx_b, :].copy()
    df_swapped[["sepal length (cm)", "sepal width (cm)"]] = swap
    df_swapped["Class"] = 1

    # 2) Outlier injection (±5σ) on random rows
    idx_o = rng.choice(df.index.difference(idx_b), size=n_anom_each, replace=False)
    df_out = df.loc[idx_o, :].copy()
    noise = rng.normal(loc=0.0, scale=OUTLIER_STD, size=(n_anom_each, 4))
    df_out[X.columns] = df_out[X.columns].to_numpy() + noise
    df_out["Class"] = 1

    # 3) Hybrid concatenation (first 2 feats from A, last 2 from B)
    remaining = df.index.difference(pd.Index(idx_b).union(pd.Index(idx_o)))
    idx_c1 = rng.choice(remaining, size=n_anom_each, replace=False)
    idx_c2 = rng.choice(remaining.difference(idx_c1), size=n_anom_each, replace=False)
    df_hyb = df.loc[idx_c1, :].copy()
    df_hyb[["petal length (cm)", "petal width (cm)"]] = df.loc[idx_c2, ["petal length (cm)", "petal width (cm)"]].to_numpy()
    df_hyb["Class"] = 1

    df_anom = pd.concat([df_swapped, df_out, df_hyb], axis=0)
    df_all = pd.concat([df, df_anom], axis=0, ignore_index=True).drop_duplicates(keep="first")
    # Ensure ~165 rows (150 + 15). If collisions occurred, sample more anomalies (rare).
    if df_all["Class"].sum() < 15:
        deficit = 15 - int(df_all["Class"].sum())
        extra = df.sample(deficit, random_state=RNG_SEED).copy()
        extra["Class"] = 1
        df_all = pd.concat([df_all, extra], ignore_index=True)

    # Save
    out_csv = "data/processed/iris_anomaly.csv"
    df_all.to_csv(out_csv, index=False)

    meta = {
        "name": "Iris-Anomaly",
        "base": "UCI Iris (ID 53)",
        "rows": int(df_all.shape[0]),
        "features": 4,
        "anomalies": int(df_all["Class"].sum()),
        "anomaly_ratio": float(df_all["Class"].mean()),
        "seed": RNG_SEED,
        "construction": ["feature_swapping", "outlier_injection_±5σ", "hybrid_concatenation"],
        "preprocessing": "z-score on all four features (no dimensionality reduction)"
    }
    with open("metadata/iris_anomaly_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Wrote {out_csv} and metadata/iris_anomaly_meta.json")

if __name__ == "__main__":
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("metadata", exist_ok=True)
    main()