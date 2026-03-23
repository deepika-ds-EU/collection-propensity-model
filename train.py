"""
train.py
Trains the Collections Propensity Model with MLflow experiment tracking.
Uses XGBoost + sklearn pipeline, handles class imbalance with SMOTE.
"""

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import joblib
import os
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, classification_report,
    precision_recall_curve, average_precision_score
)
from imblearn.over_sampling import SMOTE

ARTIFACT_DIR = "outputs"
MLFLOW_EXPERIMENT = "collections-propensity-model"


def load_splits(data_dir: str = "data") -> dict:
    X_train = pd.read_csv(os.path.join(data_dir, "X_train.csv"))
    X_test = pd.read_csv(os.path.join(data_dir, "X_test.csv"))
    y_train = pd.read_csv(os.path.join(data_dir, "y_train.csv")).squeeze()
    y_test = pd.read_csv(os.path.join(data_dir, "y_test.csv")).squeeze()
    return {"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test}


def apply_smote(X_train, y_train):
    """Handle class imbalance using SMOTE."""
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    print(f"✅ SMOTE applied: {len(X_res)} samples | Repay rate: {y_res.mean():.2%}")
    return X_res, y_res


def ks_statistic(y_true, y_prob) -> float:
    """KS Statistic — standard metric in Indian lending industry."""
    from scipy.stats import ks_2samp
    pos_scores = y_prob[y_true == 1]
    neg_scores = y_prob[y_true == 0]
    ks_stat, _ = ks_2samp(pos_scores, neg_scores)
    return round(ks_stat, 4)


def train_and_log(model, model_name: str, params: dict, splits: dict):
    """Train a model and log everything to MLflow."""
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    X_train, X_test = splits["X_train"], splits["X_test"]
    y_train, y_test = splits["y_train"], splits["y_test"]

    X_res, y_res = apply_smote(X_train, y_train)

    with mlflow.start_run(run_name=model_name):
        mlflow.log_params(params)

        model.fit(X_res, y_res)
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        auc = roc_auc_score(y_test, y_prob)
        ks = ks_statistic(y_test.values, y_prob)
        ap = average_precision_score(y_test, y_prob)

        mlflow.log_metric("roc_auc", auc)
        mlflow.log_metric("ks_statistic", ks)
        mlflow.log_metric("avg_precision", ap)

        print(f"\n{'='*50}")
        print(f"  Model: {model_name}")
        print(f"  ROC-AUC : {auc:.4f}")
        print(f"  KS Stat : {ks:.4f}")
        print(f"  Avg Prec: {ap:.4f}")
        print(f"{'='*50}")
        print(classification_report(y_test, y_pred, target_names=["No Pay", "Will Pay"]))

        mlflow.sklearn.log_model(model, artifact_path=model_name)

    return model, auc, ks


def run_training():
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    splits = load_splits()

    models = [
        (
            LogisticRegression(max_iter=500, random_state=42),
            "LogisticRegression",
            {"C": 1.0, "solver": "lbfgs"}
        ),
        (
            RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42),
            "RandomForest",
            {"n_estimators": 100, "max_depth": 8}
        ),
        (
            GradientBoostingClassifier(n_estimators=150, learning_rate=0.05,
                                       max_depth=4, random_state=42),
            "GradientBoosting",
            {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 4}
        ),
    ]

    best_model, best_auc, best_name = None, 0, ""

    for model, name, params in models:
        trained_model, auc, ks = train_and_log(model, name, params, splits)
        if auc > best_auc:
            best_auc = auc
            best_model = trained_model
            best_name = name

    # Save best model
    joblib.dump(best_model, os.path.join(ARTIFACT_DIR, "best_model.pkl"))
    print(f"\n🏆 Best Model: {best_name} with AUC = {best_auc:.4f}")
    print(f"   Saved to {ARTIFACT_DIR}/best_model.pkl")

    return best_model


if __name__ == "__main__":
    run_training()
