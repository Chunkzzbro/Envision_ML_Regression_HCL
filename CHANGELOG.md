# Changelog

## v0.1
Initial project structure

## v0.2 — Sprint 1: Data Ingestion
- Added src/utils/logger.py — centralized logging
- Added src/utils/config.py — project path configuration
- Added src/ingestion/load_sales_data.py — train.csv loader
- Added src/ingestion/load_store_data.py — store.csv loader
- Added src/ingestion/merge_datasets.py — dataset merger (left join on Store)
- Added tests/test_ingestion.py — 12 unit tests (all passing)
- Generated data/interim/merged_data.csv (1,017,209 rows x 18 columns)

## v0.3 — Sprint 2: Data Preprocessing
- Added src/preprocessing/missing_value_handler.py — null imputation
- Added src/preprocessing/closed_store_filter.py — removes closed/zero-sales rows
- Added src/preprocessing/categorical_encoding.py — integer encoding for categoricals
- Added tests/test_preprocessing.py — 9 unit tests (all passing)

## v0.4 — Sprint 3: Exploratory Data Analysis
- Added src/eda/sales_distribution.py — histogram + boxplot + stats
- Added src/eda/seasonality_analysis.py — monthly/yearly trends + day-of-week
- Added src/eda/promotion_analysis.py — promo vs no-promo lift analysis
- Added tests/test_eda.py — 6 unit tests (all passing)
