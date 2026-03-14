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
from tuning.hyperparameter_tuning import tune_xgboost, tune_lightgbm

@pytest.fixture(scope="module")
def train_data():
    d = pd.read_csv(MERGED_CSV, nrows=3000)
    d = handle_missing_values(d)
    d = filter_closed_stores(d)
    d = encode_categoricals(d)
    d = extract_date_features(d)
    d = extract_promotion_features(d)
    d = extract_competition_features(d)
    drop_cols = [c for c in ["Date", "Customers", "PromoInterval"] if c in d.columns]
    d = d.drop(columns=drop_cols).select_dtypes(include=[np.number])
    X = d.drop(columns=["Sales"])
    y = d["Sales"]
    return X, y

class TestTuneXGBoost:
    def test_returns_model_and_params(self, train_data):
        X, y = train_data
        model, params, cv_score = tune_xgboost(X, y, n_iter=2, cv=2)
        assert model is not None
        assert isinstance(params, dict)
        assert cv_score > 0

    def test_tuned_model_predicts(self, train_data):
        X, y = train_data
        model, _, _ = tune_xgboost(X, y, n_iter=2, cv=2)
        preds = model.predict(X)
        assert len(preds) == len(X)

class TestTuneLightGBM:
    def test_returns_model_and_params(self, train_data):
        X, y = train_data
        model, params, cv_score = tune_lightgbm(X, y, n_iter=2, cv=2)
        assert model is not None
        assert isinstance(params, dict)
        assert cv_score > 0

    def test_tuned_model_predicts(self, train_data):
        X, y = train_data
        model, _, _ = tune_lightgbm(X, y, n_iter=2, cv=2)
        preds = model.predict(X)
        assert len(preds) == len(X)
