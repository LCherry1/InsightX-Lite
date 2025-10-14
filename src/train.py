"""
Train a baseline Logistic Regression model on engineered features.
Writes models/model.pkl
"""
import os, joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score

BASE = os.path.dirname(os.path.dirname(__file__))
FEAT = os.path.join(BASE, "data", "processed", "features.parquet")
MODEL = os.path.join(BASE, "models", "model.pkl")

def main():
    df = pd.read_parquet(FEAT)
    y = df["is_fraud"].astype(int).values
    X = df.drop(columns=["is_fraud","application_id"])

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("clf", LogisticRegression(max_iter=200))
    ])
    pipe.fit(X_train, y_train)

    p = pipe.predict_proba(X_val)[:,1]
    roc = roc_auc_score(y_val, p)
    pr  = average_precision_score(y_val, p)
    print(f"Validation ROC-AUC: {roc:.3f} | PR-AUC: {pr:.3f}")

    os.makedirs(os.path.dirname(MODEL), exist_ok=True)
    joblib.dump(pipe, MODEL)
    print(f"Saved {MODEL}")

if __name__ == "__main__":
    main()
