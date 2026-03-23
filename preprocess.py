"""
preprocess.py
Feature engineering and preprocessing for collections propensity model.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from pathlib import Path


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Derived ratios — high signal features in collections
    df["emi_to_income_ratio"] = (df["emi_amount"] / df["monthly_income"]).round(3)
    df["repayment_progress"] = (df["total_emis_paid"] / df["loan_tenure_months"]).round(3)
    df["dpd_trend"] = (df["dpd_current"] - df["dpd_3m_avg"]).round(1)  # worsening if +ve
    df["contact_efficiency"] = df["rpc_rate"] * (1 - df["broken_promises"] / 5)
    df["outstanding_amount"] = (
        df["loan_amount"] - df["total_emis_paid"] * df["emi_amount"]
    ).clip(lower=0)
    df["payment_recency_score"] = 1 / (1 + df["last_payment_days_ago"] / 30)

    # Bucket DPD into risk bands (common in NBFC ops)
    df["dpd_bucket"] = pd.cut(
        df["dpd_current"],
        bins=[0, 30, 60, 90, 120, 180, np.inf],
        labels=["0-30", "31-60", "61-90", "91-120", "121-180", "180+"],
    ).astype(str)

    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cat_cols = ["gender", "employment_type", "state", "area_type", "dpd_bucket"]
    for col in cat_cols:
        le = LabelEncoder()
        df[col + "_enc"] = le.fit_transform(df[col].astype(str))
    return df


def get_feature_columns() -> list:
    return [
        "age", "monthly_income", "loan_amount", "loan_tenure_months",
        "interest_rate", "emi_amount", "dpd_current", "dpd_3m_avg", "dpd_6m_avg",
        "missed_emis", "total_emis_paid", "broken_promises",
        "calls_attempted", "calls_connected", "rpc_rate",
        "last_payment_days_ago", "partial_payment_made", "partial_payment_ratio",
        "bureau_score", "existing_loans_count", "credit_utilization",
        "emi_to_income_ratio", "repayment_progress", "dpd_trend",
        "contact_efficiency", "outstanding_amount", "payment_recency_score",
        "gender_enc", "employment_type_enc", "state_enc", "area_type_enc", "dpd_bucket_enc",
    ]


def run_preprocessing(input_path: str, output_path: str) -> pd.DataFrame:
    df = pd.read_csv(input_path)
    df = engineer_features(df)
    df = encode_categoricals(df)
    df.to_csv(output_path, index=False)
    print(f"Preprocessed data saved → {output_path} | Shape: {df.shape}")
    return df


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    run_preprocessing(
        str(base / "data" / "raw_collections_data.csv"),
        str(base / "data" / "processed_collections_data.csv"),
    )
