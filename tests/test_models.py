import os, sys
import pytest
import pandas as pd
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from utils.config import MERGED_CSV
from preprocessing.missing_value_handler import handle_missing_values
from preprocessing.closed_store_filter import filter_closed_stores
from preprocessing.categorical_encoding import encode_categoricals
from features.date_features import extract_date_features
from features.promotion_features import extract_promotion_features
from features.competition_features import extract_competition_features

@pytest.fixture(scope="module")
def model_df():
    d = pd.read_csv(MERGED_CSV, nrows=5000)
    d = handle_missing_values(d)
    d = filter_closed_stores(d)
    d = encode_categoricals(d)
    d = extract_date_features(d)
    d = extract_promotion_features(d)
    d = extract_competition_features(d)
    drop_cols = [c for c in ["Date", "Customers", "PromoInterval"] if c in d.columns]
    d = d.drop(columns=drop_cols)
    d = d.select_dtypes(include=[np.number])
    return d

from models.linear_regression import train_linear_regression
from models.random_forest import train_random_forest
from models.xgboost_model import train_xgboost
from models.lightgbm_model import train_lightgbm

class TestLinearRegression:
    def test_returns_metrics(self, model_df):
        _, metrics, _ = train_linear_regression(model_df)
        for k in ["rmse", "mae", "r2", "rmspe"]:
            assert k in metrics

    def test_r2_positive(self, model_df):
        _, metrics, _ = train_linear_regression(model_df)
        assert metrics["r2"] > 0

class TestRandomForest:
    def test_returns_metrics(self, model_df):
        _, metrics, _ = train_random_forest(model_df)
        for k in ["rmse", "mae", "r2", "rmspe"]:
            assert k in metrics

    def test_r2_positive(self, model_df):
        _, metrics, _ = train_random_forest(model_df)
        assert metrics["r2"] > 0

class TestXGBoost:
    def test_returns_metrics(self, model_df):
        _, metrics, _ = train_xgboost(model_df)
        for k in ["rmse", "mae", "r2", "rmspe"]:
            assert k in metrics

    def test_r2_positive(self, model_df):
        _, metrics, _ = train_xgboost(model_df)
        assert metrics["r2"] > 0

class TestLightGBM:
    def test_returns_metrics(self, model_df):
        _, metrics, _ = train_lightgbm(model_df)
        for k in ["rmse", "mae", "r2", "rmspe"]:
            assert k in metrics

    def test_r2_positive(self, model_df):
        _, metrics, _ = train_lightgbm(model_df)
        assert metrics["r2"] > 0
