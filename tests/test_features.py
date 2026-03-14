import os, sys
import pytest
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from utils.config import MERGED_CSV
from preprocessing.missing_value_handler import handle_missing_values
from preprocessing.closed_store_filter import filter_closed_stores
from preprocessing.categorical_encoding import encode_categoricals
from features.date_features import extract_date_features
from features.promotion_features import extract_promotion_features
from features.competition_features import extract_competition_features

@pytest.fixture(scope="module")
def df():
    d = pd.read_csv(MERGED_CSV, nrows=5000)
    d = handle_missing_values(d)
    d = filter_closed_stores(d)
    d = encode_categoricals(d)
    return d

class TestDateFeatures:
    def test_new_columns_exist(self, df):
        result = extract_date_features(df)
        for col in ["Year", "Month", "Day", "WeekOfYear", "IsWeekend", "IsMonthStart", "IsMonthEnd"]:
            assert col in result.columns, f"Missing {col}"

    def test_month_range(self, df):
        result = extract_date_features(df)
        assert result["Month"].between(1, 12).all()

    def test_weekend_binary(self, df):
        result = extract_date_features(df)
        assert result["IsWeekend"].isin([0, 1]).all()

class TestPromotionFeatures:
    def test_new_columns_exist(self, df):
        result = extract_date_features(df)
        result = extract_promotion_features(result)
        assert "Promo2Active" in result.columns
        assert "PromoCombo" in result.columns

    def test_promo_combo_range(self, df):
        result = extract_date_features(df)
        result = extract_promotion_features(result)
        assert result["PromoCombo"].between(0, 2).all()

class TestCompetitionFeatures:
    def test_new_columns_exist(self, df):
        result = extract_competition_features(df)
        assert "CompetitionOpen" in result.columns
        assert "CompetitionDistanceLog" in result.columns

    def test_competition_open_non_negative(self, df):
        result = extract_competition_features(df)
        assert (result["CompetitionOpen"] >= 0).all()

    def test_log_distance_finite(self, df):
        result = extract_competition_features(df)
        assert result["CompetitionDistanceLog"].notna().all()
