"""
test_pipeline.py
Unit tests for the Collections Propensity Model pipeline.
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from simulate_data import simulate_nbfc_collections_data
from preprocess import engineer_features, NUMERIC_COLS, CATEGORICAL_COLS


class TestDataSimulation:
    def test_simulation_shape(self):
        df = simulate_nbfc_collections_data(100)
        assert len(df) == 100

    def test_no_null_values(self):
        df = simulate_nbfc_collections_data(200)
        assert df.isnull().sum().sum() == 0

    def test_target_is_binary(self):
        df = simulate_nbfc_collections_data(200)
        assert set(df["will_pay_30d"].unique()).issubset({0, 1})

    def test_dpd_range(self):
        df = simulate_nbfc_collections_data(500)
        assert df["dpd"].min() >= 0
        assert df["dpd"].max() <= 365

    def test_bureau_score_range(self):
        df = simulate_nbfc_collections_data(500)
        assert df["bureau_score"].between(300, 900).all()

    def test_repayment_rate_realistic(self):
        df = simulate_nbfc_collections_data(2000)
        rate = df["will_pay_30d"].mean()
        # Should be between 20% and 80% — realistic collections repayment
        assert 0.20 <= rate <= 0.80


class TestFeatureEngineering:
    @pytest.fixture
    def sample_df(self):
        return simulate_nbfc_collections_data(200)

    def test_call_connect_rate_range(self, sample_df):
        df = engineer_features(sample_df)
        assert df["call_connect_rate"].between(0, 1).all()

    def test_ptp_reliability_range(self, sample_df):
        df = engineer_features(sample_df)
        assert df["ptp_reliability"].between(0, 1).all()

    def test_repayment_progress_range(self, sample_df):
        df = engineer_features(sample_df)
        assert (df["repayment_progress"] >= 0).all()

    def test_new_features_created(self, sample_df):
        df = engineer_features(sample_df)
        expected_new_cols = [
            "call_connect_rate", "ptp_reliability",
            "emi_stress_ratio", "bounce_trend", "repayment_progress"
        ]
        for col in expected_new_cols:
            assert col in df.columns, f"Missing feature: {col}"

    def test_no_inf_values(self, sample_df):
        df = engineer_features(sample_df)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        assert not np.isinf(df[numeric_cols].values).any()


class TestScoringLogic:
    def test_priority_bucket_assignment(self):
        from score import assign_priority_bucket
        assert assign_priority_bucket(0.80) == "HIGH"
        assert assign_priority_bucket(0.50) == "MEDIUM"
        assert assign_priority_bucket(0.20) == "LOW"

    def test_high_threshold(self):
        from score import assign_priority_bucket
        assert assign_priority_bucket(0.65) == "HIGH"
        assert assign_priority_bucket(0.64) == "MEDIUM"

    def test_low_threshold(self):
        from score import assign_priority_bucket
        assert assign_priority_bucket(0.40) == "MEDIUM"
        assert assign_priority_bucket(0.39) == "LOW"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
