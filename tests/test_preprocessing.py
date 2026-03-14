import os, sys
import pytest
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from utils.config import MERGED_CSV
from preprocessing.missing_value_handler import handle_missing_values
from preprocessing.closed_store_filter import filter_closed_stores
from preprocessing.categorical_encoding import encode_categoricals

@pytest.fixture(scope="module")
def merged_df():
    return pd.read_csv(MERGED_CSV, nrows=5000)

class TestMissingValues:
    def test_no_nulls_in_key_columns(self, merged_df):
        result = handle_missing_values(merged_df)
        for col in ["CompetitionDistance", "CompetitionOpenSinceMonth", "CompetitionOpenSinceYear",
                     "Promo2SinceWeek", "Promo2SinceYear", "PromoInterval"]:
            assert result[col].isnull().sum() == 0, f"Nulls remain in {col}"

    def test_preserves_row_count(self, merged_df):
        result = handle_missing_values(merged_df)
        assert len(result) == len(merged_df)

class TestClosedStoreFilter:
    def test_no_closed_stores(self, merged_df):
        result = filter_closed_stores(merged_df)
        assert (result["Open"] == 1).all()

    def test_no_zero_sales(self, merged_df):
        result = filter_closed_stores(merged_df)
        assert (result["Sales"] > 0).all()

    def test_row_count_reduced(self, merged_df):
        result = filter_closed_stores(merged_df)
        assert len(result) <= len(merged_df)

class TestCategoricalEncoding:
    def test_state_holiday_is_int(self, merged_df):
        result = encode_categoricals(merged_df)
        assert result["StateHoliday"].dtype in [int, "int64", "int32"]

    def test_store_type_is_int(self, merged_df):
        result = encode_categoricals(merged_df)
        assert result["StoreType"].dtype in [int, "int64", "int32"]

    def test_assortment_is_int(self, merged_df):
        result = encode_categoricals(merged_df)
        assert result["Assortment"].dtype in [int, "int64", "int32"]

    def test_no_unknown_store_types(self, merged_df):
        result = encode_categoricals(merged_df)
        assert result["StoreType"].isin([0, 1, 2, 3, 4]).all()
