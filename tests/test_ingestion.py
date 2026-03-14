"""
Unit tests for the data ingestion module.
"""

import os
import sys
import pytest
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from utils.config import TRAIN_CSV, STORE_CSV, INTERIM_DIR
from ingestion.load_sales_data import load_sales_data
from ingestion.load_store_data import load_store_data
from ingestion.merge_datasets import merge_datasets


class TestLoadSalesData:
    def test_returns_dataframe(self):
        df = load_sales_data()
        assert isinstance(df, pd.DataFrame)

    def test_has_required_columns(self):
        df = load_sales_data()
        required = ["Store", "DayOfWeek", "Date", "Sales", "Open", "Promo"]
        for col in required:
            assert col in df.columns, f"Missing column: {col}"

    def test_not_empty(self):
        df = load_sales_data()
        assert len(df) > 0

    def test_file_not_found_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_sales_data(str(tmp_path / "nonexistent.csv"))


class TestLoadStoreData:
    def test_returns_dataframe(self):
        df = load_store_data()
        assert isinstance(df, pd.DataFrame)

    def test_has_required_columns(self):
        df = load_store_data()
        required = ["Store", "StoreType", "Assortment", "CompetitionDistance"]
        for col in required:
            assert col in df.columns, f"Missing column: {col}"

    def test_not_empty(self):
        df = load_store_data()
        assert len(df) > 0

    def test_file_not_found_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_store_data(str(tmp_path / "nonexistent.csv"))


class TestMergeDatasets:
    def test_merge_returns_dataframe(self):
        sales_df = load_sales_data()
        store_df = load_store_data()
        output_path = os.path.join(INTERIM_DIR, "test_merged.csv")
        merged = merge_datasets(sales_df, store_df, output_path)
        assert isinstance(merged, pd.DataFrame)
        # Cleanup
        if os.path.exists(output_path):
            os.remove(output_path)

    def test_merge_has_both_column_sets(self):
        sales_df = load_sales_data()
        store_df = load_store_data()
        output_path = os.path.join(INTERIM_DIR, "test_merged2.csv")
        merged = merge_datasets(sales_df, store_df, output_path)
        assert "Sales" in merged.columns
        assert "StoreType" in merged.columns
        if os.path.exists(output_path):
            os.remove(output_path)

    def test_merge_row_count_matches_sales(self):
        sales_df = load_sales_data()
        store_df = load_store_data()
        output_path = os.path.join(INTERIM_DIR, "test_merged3.csv")
        merged = merge_datasets(sales_df, store_df, output_path)
        assert len(merged) == len(sales_df), "Left join should preserve sales row count"
        if os.path.exists(output_path):
            os.remove(output_path)

    def test_merged_csv_is_created(self):
        sales_df = load_sales_data()
        store_df = load_store_data()
        output_path = os.path.join(INTERIM_DIR, "test_merged4.csv")
        merge_datasets(sales_df, store_df, output_path)
        assert os.path.exists(output_path)
        if os.path.exists(output_path):
            os.remove(output_path)
