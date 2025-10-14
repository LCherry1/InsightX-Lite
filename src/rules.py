import pandas as pd
import numpy as np

"""
Rule engine for DetectX-Lite.
Includes:
- score_rules(): for main model pipeline (used in training/prediction)
- score_rules_verbose(): for explainability in Streamlit case view
"""


def _ensure_numeric(X, col, default=0):
    """Return numeric Series with same length as X."""
    if col in X:
        return pd.to_numeric(X[col], errors="coerce").fillna(default)
    # fallback if not in DataFrame
    return pd.Series([default] * len(X), index=X.index)


def score_rules(X: pd.DataFrame) -> pd.DataFrame:
    """
    Fast, compatible version used during model training/prediction.
    Returns DataFrame with single column 'rule_score' (0–100).
    """
    income = _ensure_numeric(X, "income")
    expenses = _ensure_numeric(X, "expenses")
    requested_amount = _ensure_numeric(X, "requested_amount")
    credit_score = _ensure_numeric(X, "credit_score")
    prior_defaults = _ensure_numeric(X, "prior_defaults")

    score = np.zeros(len(X), dtype=float)

    # R1: prior defaults
    score += (prior_defaults > 0) * 20

    # R2: expenses exceed income (negative cash flow)
    score += (expenses > income) * 20

    # R3: very low credit score
    score += (credit_score < 520) * 25

    # R4: amount-to-income ratio too high
    ratio = requested_amount / income.replace(0, np.nan)
    score += (ratio > 6).fillna(False) * 25

    score = np.clip(score, 0, 100)
    return pd.DataFrame({"rule_score": score})


def score_rules_verbose(X: pd.DataFrame) -> pd.DataFrame:
    """
    Returns:
      - rule_score: numeric 0–100
      - fired_rules: list of {name, weight, reason} per row
    """
    df = X.copy()
    out_score = np.zeros(len(df), dtype=float)
    fired_all = [[] for _ in range(len(df))]

    def add_rule(mask, weight, name, reason_fn):
        fired_idx = df.index[mask.fillna(False)]
        out_score[mask.fillna(False).to_numpy()] += weight
        for i in fired_idx:
            fired_all[df.index.get_loc(i)].append(
                {"name": name, "weight": int(weight), "reason": reason_fn(df.loc[i])}
            )

    income = _ensure_numeric(df, "income")
    expenses = _ensure_numeric(df, "expenses")
    requested_amount = _ensure_numeric(df, "requested_amount")
    credit_score = _ensure_numeric(df, "credit_score")
    prior_defaults = _ensure_numeric(df, "prior_defaults")

    # R1
    mask = prior_defaults > 0
    add_rule(
        mask,
        20,
        "Prior defaults",
        lambda r: f"prior_defaults={int(r.get('prior_defaults', 0))} > 0",
    )

    # R2
    mask = expenses > income
    add_rule(
        mask,
        20,
        "Negative cash flow",
        lambda r: f"expenses {int(r.get('expenses',0)):,} > income {int(r.get('income',0)):,}",
    )

    # R3
    mask = credit_score < 520
    add_rule(
        mask,
        25,
        "Low credit score",
        lambda r: f"credit_score={int(r.get('credit_score',0))} < 520",
    )

    # R4
    ratio = requested_amount / income.replace(0, np.nan)
    mask = ratio > 6
    add_rule(
        mask,
        25,
        "Amount-to-income ratio",
        lambda r: f"requested_amount≈{int(r.get('requested_amount',0)):,} vs income≈{int(r.get('income',0)):,} (ratio > 6)",
    )

    out_score = np.clip(out_score, 0, 100)
    return pd.DataFrame({"rule_score": out_score, "fired_rules": fired_all})
