"""
Load model and produce ML scores; combine with rule scores for final_risk.
"""

import os, joblib, pandas as pd, numpy as np
from .rules import score_rules

BASE = os.path.dirname(os.path.dirname(__file__))
FEAT = os.path.join(BASE, "data", "processed", "features.parquet")
MODEL = os.path.join(BASE, "models", "model.pkl")


def load_data():
    df = pd.read_parquet(FEAT)
    # keep labels + ids in meta so we can return is_fraud to the app
    meta = df[["application_id", "is_fraud"]].copy()
    # X = features only
    X = df.drop(columns=["is_fraud", "application_id"])
    return X, meta


def load_model():
    return joblib.load(MODEL)


def score():
    X, meta = load_data()
    model = load_model()

    # ML score in 0–100
    ml_score = model.predict_proba(X)[:, 1] * 100.0

    # Rule score (0–100)
    rules = score_rules(X)

    # Blend both (ignore the Pylance squiggle; at runtime this is fine)
    final = 0.6 * rules["rule_score"].to_numpy() + 0.4 * ml_score
    band = pd.cut(final, bins=[-1, 39, 69, 100], labels=["Low", "Medium", "High"])

    out = meta.copy()  # includes application_id + is_fraud ✅
    out["rule_score"] = rules["rule_score"].to_numpy()
    out["ml_score"] = ml_score
    out["final_risk"] = final
    out["risk_band"] = band.astype(str)
    return out


if __name__ == "__main__":
    print(score().head())
