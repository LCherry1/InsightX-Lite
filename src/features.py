"""
Build engineered features from data/raw/applications.csv
Writes data/processed/features.parquet
"""
import os, pandas as pd, numpy as np
from collections import Counter

BASE = os.path.dirname(os.path.dirname(__file__))
RAW = os.path.join(BASE, "data", "raw", "applications.csv")
OUT = os.path.join(BASE, "data", "processed", "features.parquet")

def freq_counts(series):
    c = series.value_counts()
    return series.map(c)

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["req_to_income"] = df["requested_amount"] / (df["income"].replace(0, np.nan))
    X["exp_to_income"] = df["expenses"] / (df["income"].replace(0, np.nan))
    # reuse frequencies
    X["device_reuse_count"] = freq_counts(df["device_id"])
    X["bank_reuse_count"] = freq_counts(df["bank_account"])
    X["ip_reuse_count"] = freq_counts(df["ip"])
    X["address_reuse_count"] = freq_counts(df["address"])
    # simple risk proxies
    X["low_credit_flag"] = (df["credit_score"] < 520).astype(int)
    X["prior_default_flag"] = df["prior_defaults"].astype(int)
    X["temp_email_flag"] = df["email"].str.contains("mailinator|tempmail", case=False, regex=True).astype(int)
    # requested buckets
    X["high_request_flag"] = (df["requested_amount"] >= 80000).astype(int)
    # fillna and clip
    X = X.fillna(0.0)
    X = X.clip(lower=0, upper=999999)
    return X

def main():
    df = pd.read_csv(RAW)
    y = df["is_fraud"].astype(int)
    X = build_features(df)
    # attach y and application_id for reference
    out = X.copy()
    out["is_fraud"] = y.values
    out["application_id"] = df["application_id"].values
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out.to_parquet(OUT, index=False)
    print(f"Wrote {OUT} with shape {out.shape}")

if __name__ == "__main__":
    main()
