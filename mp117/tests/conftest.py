"""Tiny synthetic data + tiny model: tests never need the real CSVs."""
import numpy as np
import pandas as pd
import pytest

from mp117.config import load_params
from mp117.features import build_pipeline, feature_columns
from sklearn.linear_model import Ridge


@pytest.fixture(scope="session")
def params():
    return load_params()


@pytest.fixture(scope="session")
def raw_df():
    rng = np.random.default_rng(0)
    n = 80
    df = pd.DataFrame({
        "record_id": [f"R{i:05d}" for i in range(n)],
        "date": pd.date_range("2026-01-01", periods=n).strftime("%Y-%m-%d"),
        "worker_exp_yr": rng.integers(0, 30, n),
        "rain_mm_week": rng.integers(0, 300, n),
        "slope_deg": rng.integers(0, 35, n),
        "temp_c": rng.uniform(10, 35, n).round(1),
        "bush_age_yr": rng.integers(1, 80, n),
        "hours_worked": rng.uniform(4, 10, n).round(1),
        "flush": rng.choice(["first", "second", "monsoon"], n),
        "section": rng.choice(["Upper Garden", "Lower Garden", "River Side"], n),
    })
    df["kg_per_worker"] = (df.hours_worked * 3 + df.worker_exp_yr * 0.2).round(1)
    return df


@pytest.fixture(scope="session")
def tiny_model(raw_df, params):
    feats = feature_columns(params)
    return build_pipeline(Ridge(1.0), params).fit(raw_df[feats], raw_df["kg_per_worker"])
