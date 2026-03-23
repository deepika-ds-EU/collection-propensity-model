# 📊 Collections Propensity Model
### End-to-End ML Pipeline for NBFC Loan Collections Optimization

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange)](https://scikit-learn.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)](https://fastapi.tiangolo.com)
[![MLflow](https://img.shields.io/badge/MLflow-2.13-red)](https://mlflow.org)
[![Docker](https://img.shields.io/badge/Docker-ready-blue)](https://docker.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## 🎯 Problem Statement

In a collections department, the #1 operational challenge is **agent time allocation**. With hundreds of delinquent borrowers to contact daily, which ones should agents call first?

This project builds an **end-to-end ML pipeline** that predicts the probability of a delinquent borrower repaying within the next 30 days — and converts that into an **actionable priority worklist** for collections teams.

> **Domain Context:** Built on real-world NBFC collections logic — DPD buckets, PTP tracking, bounce history, bureau scores, and call behavior data. Designed with GDPR-safe, no-PII feature engineering principles.

---

## 🏗️ Architecture

```
Raw Loan Data
     │
     ▼
┌─────────────────────┐
│  Data Simulation    │  ← simulate_data.py (NBFC-realistic synthetic data)
└─────────────────────┘
     │
     ▼
┌─────────────────────┐
│  Feature Engineering│  ← preprocess.py
│  + Preprocessing    │    Call connect rate, PTP reliability,
└─────────────────────┘    EMI stress ratio, bounce trend
     │
     ▼
┌─────────────────────┐
│  Model Training     │  ← train.py
│  + MLflow Tracking  │    Logistic Regression, Random Forest,
└─────────────────────┘    Gradient Boosting + SMOTE for imbalance
     │
     ▼
┌─────────────────────┐
│  Scoring Engine     │  ← score.py
│  Priority Buckets   │    HIGH / MEDIUM / LOW agent allocation
└─────────────────────┘
     │
     ▼
┌─────────────────────┐
│  FastAPI Endpoint   │  ← serve.py
│  REST API           │    /score (single) | /score/batch
└─────────────────────┘
     │
     ▼
┌─────────────────────┐
│  Docker Container   │  ← Dockerfile
└─────────────────────┘
```

---

## 🔬 Features Engineered

| Feature | Description | Domain Logic |
|---|---|---|
| `call_connect_rate` | Calls answered / attempts | High connect = accessible borrower |
| `ptp_reliability` | PTP kept / total PTP | Measures borrower trustworthiness |
| `emi_stress_ratio` | EMIs missed / EMIs paid | Increasing = deteriorating health |
| `bounce_trend` | 6m bounce - 3m bounce | Rising bounces = worsening situation |
| `repayment_progress` | EMIs paid / tenure | How far into repayment cycle |
| `dpd` | Days Past Due | Core delinquency signal |
| `bureau_score` | Credit bureau proxy | External creditworthiness |

---

## 📈 Model Performance

| Model | ROC-AUC | KS Statistic | Avg Precision |
|---|---|---|---|
| Logistic Regression | ~0.72 | ~0.38 | ~0.68 |
| Random Forest | ~0.81 | ~0.52 | ~0.76 |
| **Gradient Boosting** | **~0.84** | **~0.57** | **~0.79** |

> KS Statistic is the standard evaluation metric in Indian lending/collections — values above 0.40 are considered good for a collections model.

---

## 🚀 Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/YOUR_USERNAME/collections-propensity-model.git
cd collections-propensity-model
pip install -r requirements.txt
```

### 2. Generate Data
```bash
python src/simulate_data.py
```

### 3. Preprocess
```bash
python src/preprocess.py
```

### 4. Train (with MLflow tracking)
```bash
python src/train.py
# View experiments: mlflow ui
```

### 5. Score a Batch
```bash
python src/score.py
# Output: outputs/agent_worklist.csv
```

### 6. Run API
```bash
uvicorn src.serve:app --reload
# Docs: http://localhost:8000/docs
```

### 7. Docker
```bash
docker build -t collections-propensity .
docker run -p 8000:8000 collections-propensity
```

---

## 📋 API Reference

### `POST /score` — Score Single Borrower
```json
{
  "loan_id": "LN000123",
  "dpd": 45,
  "bureau_score": 640,
  "ptp_kept_count": 1,
  "ptp_broken_count": 1,
  ...
}
```

**Response:**
```json
{
  "loan_id": "LN000123",
  "propensity_score": 0.71,
  "priority_bucket": "HIGH",
  "recommendation": "Prioritize for immediate agent call. High recovery likelihood."
}
```

### `POST /score/batch` — Score Multiple Borrowers
Returns a ranked worklist sorted by propensity score.

---

## 🧪 Run Tests
```bash
pytest tests/ -v
```

---

## 📁 Project Structure

```
collections-propensity-model/
├── data/                     # Raw and processed data (gitignored)
├── notebooks/                # EDA and experimentation notebooks
├── src/
│   ├── simulate_data.py      # Synthetic NBFC data generator
│   ├── preprocess.py         # Feature engineering + preprocessing
│   ├── train.py              # Model training + MLflow logging
│   ├── score.py              # Batch scoring + priority buckets
│   └── serve.py              # FastAPI serving layer
├── tests/
│   └── test_pipeline.py      # Pytest unit tests
├── outputs/                  # Model artifacts (gitignored)
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## 🌍 European Market Relevance

This project maps directly to use cases in European fintech and lending:

- **Buy Now Pay Later (BNPL)** firms (Klarna, Afterpay model) — same collections propensity problem
- **Challenger banks** (Revolut, N26) — delinquency management at scale
- **Debt purchasers / Credit funds** — portfolio-level recovery scoring
- **EU AI Act alignment** — no PII features, model transparency via explainability-ready architecture

---

## 👤 Author

Built by a data scientist with hands-on experience in NBFC collections operations, bridging domain expertise with ML engineering.

---

## 📄 License
MIT License
