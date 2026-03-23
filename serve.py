"""
serve.py
FastAPI endpoint to serve the Collections Propensity Model.
Accepts borrower data, returns propensity score + priority bucket.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(__file__))
from score import score_borrowers

app = FastAPI(
    title="Collections Propensity Model API",
    description="""
    Predicts repayment propensity for delinquent NBFC borrowers.
    Returns a probability score and priority bucket (HIGH / MEDIUM / LOW)
    to help collections agents prioritize their worklist.
    
    Built for: Indian NBFC collections operations | Compatible with EU lending standards.
    """,
    version="1.0.0"
)


class BorrowerInput(BaseModel):
    loan_id: str = Field(..., example="LN000123")
    age: int = Field(..., ge=18, le=75, example=35)
    gender: str = Field(..., example="M")
    employment_type: str = Field(..., example="Salaried")
    loan_amount: float = Field(..., example=100000)
    loan_tenure_months: int = Field(..., example=24)
    interest_rate: float = Field(..., example=18.5)
    emi_amount: float = Field(..., example=5200)
    dpd: int = Field(..., ge=0, example=45)
    bucket: str = Field(..., example="1")
    months_since_last_payment: int = Field(..., example=2)
    total_emis_paid: int = Field(..., example=8)
    total_emis_missed: int = Field(..., example=2)
    bounce_count_3m: int = Field(..., example=1)
    bounce_count_6m: int = Field(..., example=2)
    call_attempts_last_30d: int = Field(..., example=5)
    calls_answered_last_30d: int = Field(..., example=2)
    ptp_broken_count: int = Field(..., example=1)
    ptp_kept_count: int = Field(..., example=1)
    bureau_score: int = Field(..., example=640)
    existing_loan_count: int = Field(..., example=2)
    reported_defaults_ever: int = Field(..., example=0)
    state_tier: str = Field(..., example="Tier1")
    channel: str = Field(..., example="Branch")


class ScoringResponse(BaseModel):
    loan_id: str
    propensity_score: float
    priority_bucket: str
    recommendation: str


@app.get("/health")
def health_check():
    return {"status": "healthy", "model": "collections-propensity-v1"}


@app.post("/score", response_model=ScoringResponse)
def score_borrower(borrower: BorrowerInput):
    """
    Score a single borrower for repayment propensity.
    Returns probability + priority bucket for agent allocation.
    """
    try:
        df = pd.DataFrame([borrower.dict()])
        result = score_borrowers(df)
        row = result.iloc[0]

        recommendations = {
            "HIGH": "Prioritize for immediate agent call. High recovery likelihood.",
            "MEDIUM": "Schedule call within 48 hours. Moderate recovery chance.",
            "LOW": "Route to digital/SMS channel. Agent call low ROI."
        }

        return ScoringResponse(
            loan_id=row["loan_id"],
            propensity_score=float(row["propensity_score"]),
            priority_bucket=row["priority_bucket"],
            recommendation=recommendations[row["priority_bucket"]]
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/score/batch")
def score_batch(borrowers: list[BorrowerInput]):
    """Score a batch of borrowers and return ranked worklist."""
    try:
        df = pd.DataFrame([b.dict() for b in borrowers])
        result = score_borrowers(df)
        return result.to_dict(orient="records")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
