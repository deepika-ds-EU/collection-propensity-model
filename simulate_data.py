"""
simulate_data.py
Generates realistic NBFC-style collections dataset.
No real customer data used — fully synthetic.
"""

import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)


def simulate_collections_data(n_records: int = 5000) -> pd.DataFrame:
    loan_ids = [f"LN{str(i).zfill(6)}" for i in range(1, n_records + 1)]

    age = np.random.randint(22, 65, n_records)
    gender = np.random.choice(["M", "F"], n_records, p=[0.65, 0.35])
    employment_type = np.random.choice(
        ["Salaried", "Self-Employed", "Daily Wage", "Business"],
        n_records, p=[0.45, 0.25, 0.20, 0.10],
    )
    monthly_income = np.where(
        employment_type == "Salaried",
        np.random.randint(15000, 80000, n_records),
        np.random.randint(8000, 60000, n_records),
    )

    loan_amount = np.random.choice([25000, 50000, 75000, 100000, 150000, 200000], n_records)
    loan_tenure_months = np.random.choice([12, 18, 24, 36, 48], n_records)
    interest_rate = np.random.uniform(18, 36, n_records).round(2)
    emi_amount = (loan_amount * interest_rate / 1200) / (
        1 - (1 + interest_rate / 1200) ** (-loan_tenure_months)
    )
    emi_amount = emi_amount.round(0)

    dpd_current = np.random.choice(
        [30, 60, 90, 120, 150, 180], n_records, p=[0.35, 0.25, 0.20, 0.10, 0.06, 0.04]
    )
    dpd_3m_avg = dpd_current * np.random.uniform(0.7, 1.1, n_records)
    dpd_6m_avg = dpd_current * np.random.uniform(0.5, 1.2, n_records)
    missed_emis = (dpd_current / 30).astype(int).clip(1, 6)
    total_emis_paid = np.random.randint(1, loan_tenure_months, n_records)
    broken_promises = np.random.randint(0, 5, n_records)

    calls_attempted = np.random.randint(1, 20, n_records)
    calls_connected = (calls_attempted * np.random.uniform(0.1, 0.7, n_records)).astype(int)
    rpc_rate = (calls_connected / calls_attempted).round(2)

    last_payment_days_ago = np.random.randint(30, 200, n_records)
    partial_payment_made = np.random.choice([0, 1], n_records, p=[0.6, 0.4])
    partial_payment_ratio = np.where(
        partial_payment_made == 1,
        np.random.uniform(0.1, 0.9, n_records).round(2), 0.0,
    )

    bureau_score = np.random.randint(300, 750, n_records)
    existing_loans_count = np.random.randint(0, 5, n_records)
    credit_utilization = np.random.uniform(0.2, 1.0, n_records).round(2)

    state = np.random.choice(
        ["Maharashtra", "Tamil Nadu", "Karnataka", "UP", "Gujarat",
         "Rajasthan", "MP", "West Bengal", "Bihar", "Telangana"], n_records,
    )
    area_type = np.random.choice(["Urban", "Semi-Urban", "Rural"], n_records, p=[0.4, 0.35, 0.25])

    propensity_score = (
        0.30 * (bureau_score / 750)
        + 0.20 * (1 - dpd_current / 180)
        + 0.15 * rpc_rate
        + 0.10 * (partial_payment_ratio)
        + 0.10 * (monthly_income / 80000)
        + 0.08 * (1 - broken_promises / 5)
        + 0.07 * (1 - credit_utilization)
        + np.random.normal(0, 0.05, n_records)
    ).clip(0, 1)

    will_pay = (propensity_score > 0.45).astype(int)

    return pd.DataFrame({
        "loan_id": loan_ids, "age": age, "gender": gender,
        "employment_type": employment_type, "monthly_income": monthly_income,
        "loan_amount": loan_amount, "loan_tenure_months": loan_tenure_months,
        "interest_rate": interest_rate, "emi_amount": emi_amount,
        "dpd_current": dpd_current, "dpd_3m_avg": dpd_3m_avg.round(1),
        "dpd_6m_avg": dpd_6m_avg.round(1), "missed_emis": missed_emis,
        "total_emis_paid": total_emis_paid, "broken_promises": broken_promises,
        "calls_attempted": calls_attempted, "calls_connected": calls_connected,
        "rpc_rate": rpc_rate, "last_payment_days_ago": last_payment_days_ago,
        "partial_payment_made": partial_payment_made,
        "partial_payment_ratio": partial_payment_ratio,
        "bureau_score": bureau_score, "existing_loans_count": existing_loans_count,
        "credit_utilization": credit_utilization, "state": state,
        "area_type": area_type, "will_pay": will_pay,
    })


if __name__ == "__main__":
    output_path = Path(__file__).resolve().parent.parent / "data" / "raw_collections_data.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = simulate_collections_data(5000)
    df.to_csv(output_path, index=False)
    print(f"Simulated {len(df)} records saved to {output_path}")
    print(f"Class distribution:\n{df['will_pay'].value_counts(normalize=True).round(3)}")
