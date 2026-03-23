"""
score.py
Scores borrowers using the trained propensity model.
Assigns Priority Buckets: HIGH / MEDIUM / LOW for collections agents.
"""

import pandas as pd
import numpy as np
import joblib
import os
from preprocess import engineer_features, CATEGORICAL_COLS, NUMERIC_COLS

ARTIFACT_DIR = "outputs"


def load_artifacts():
    model = joblib.load(os.path.join(ARTIFACT_DIR, "best_model.pkl"))
    scaler = joblib.load(os.path.join(ARTIFACT_DIR, "scaler.pkl"))
    encoders = joblib.load(os.path.join(ARTIFACT_DIR, "label_encoders.pkl"))
    return model, scaler, encoders


def assign_priority_bucket(prob: float) -> str:
    """
    Translates model probability into actionable agent priority.
    HIGH   → Contact first (high chance of recovery)
    MEDIUM → Contact after HIGH
    LOW    → Defer or digital-only outreach
    """
    if prob >= 0.65:
        return "HIGH"
    elif prob >= 0.40:
        return "MEDIUM"
    else:
        return "LOW"


def score_borrowers(input_df: pd.DataFrame) -> pd.DataFrame:
    """
    Full scoring pipeline for a new batch of borrowers.
    Returns scored DataFrame with propensity scores and priority buckets.
    """
    model, scaler, encoders = load_artifacts()

    df = engineer_features(input_df.copy())

    # Encode categoricals
    for col in CATEGORICAL_COLS:
        le = encoders[col]
        df[col] = df[col].astype(str).map(
            lambda x, le=le: le.transform([x])[0] if x in le.classes_ else -1
        )

    feature_cols = NUMERIC_COLS + CATEGORICAL_COLS + [
        "call_connect_rate", "ptp_reliability", "emi_stress_ratio",
        "bounce_trend", "repayment_progress"
    ]

    X = df[feature_cols]
    X_scaled = pd.DataFrame(scaler.transform(X), columns=feature_cols)

    probs = model.predict_proba(X_scaled)[:, 1]

    result = input_df[["loan_id", "dpd", "bucket", "emi_amount"]].copy()
    result["propensity_score"] = np.round(probs, 4)
    result["priority_bucket"] = result["propensity_score"].apply(assign_priority_bucket)
    result = result.sort_values("propensity_score", ascending=False).reset_index(drop=True)
    result["agent_rank"] = result.index + 1

    return result


def generate_agent_worklist(scored_df: pd.DataFrame, output_path: str = "outputs/agent_worklist.csv"):
    """Saves prioritized agent worklist — what your collections team actually uses."""
    scored_df.to_csv(output_path, index=False)
    print(f"\n📋 Agent Worklist Generated: {output_path}")
    print(f"   HIGH priority: {(scored_df['priority_bucket']=='HIGH').sum()}")
    print(f"   MEDIUM priority: {(scored_df['priority_bucket']=='MEDIUM').sum()}")
    print(f"   LOW priority: {(scored_df['priority_bucket']=='LOW').sum()}")
    return scored_df


if __name__ == "__main__":
    from simulate_data import simulate_nbfc_collections_data

    # Score a fresh batch of 500 borrowers
    new_batch = simulate_nbfc_collections_data(500)
    scored = score_borrowers(new_batch)
    generate_agent_worklist(scored)
    print(scored.head(10))
