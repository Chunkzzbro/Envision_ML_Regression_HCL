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
from features.competition_features import extract_competition_features
from feature_selection.correlation_analysis import compute_correlation, get_top_correlations, drop_high_correlation
from feature_selection.vif_analysis import calculate_vif, drop_high_vif

@pytest.fixture(scope="module")
def df():
    d = pd.read_csv(MERGED_CSV, nrows=5000)
    d = handle_missing_values(d)
    d = filter_closed_stores(d)
    d = encode_categoricals(d)
    d = extract_date_features(d)
    d = extract_competition_features(d)
    return d

class TestCorrelation:
    def test_corr_matrix_square(self, df):
        corr = compute_correlation(df)
        assert corr.shape[0] == corr.shape[1]

    def test_top_correlations_returns_series(self, df):
        top = get_top_correlations(df)
        assert isinstance(top, pd.Series)
        assert len(top) > 0

    def test_drop_high_corr_reduces_or_keeps(self, df):
        result = drop_high_correlation(df, threshold=0.95)
        assert len(result.columns) <= len(df.columns)
        assert "Sales" in result.columns

class TestVIF:
    def test_vif_returns_dataframe(self, df):
        vif = calculate_vif(df)
        assert isinstance(vif, pd.DataFrame)
        assert "Feature" in vif.columns and "VIF" in vif.columns

    def test_vif_all_positive(self, df):
        vif = calculate_vif(df)
        assert (vif["VIF"] > 0).all()

    def test_drop_high_vif_keeps_target(self, df):
        result = drop_high_vif(df, threshold=10.0)
        assert "Sales" in result.columns
