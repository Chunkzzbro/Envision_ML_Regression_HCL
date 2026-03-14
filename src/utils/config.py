"""
Central configuration for file paths and project constants.
"""

import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Data directories
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
INTERIM_DIR = os.path.join(DATA_DIR, "interim")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")

# Raw data files
TRAIN_CSV = os.path.join(RAW_DIR, "train.csv")
STORE_CSV = os.path.join(RAW_DIR, "store.csv")
TEST_CSV = os.path.join(RAW_DIR, "test.csv")

# Interim outputs
MERGED_CSV = os.path.join(INTERIM_DIR, "merged_data.csv")

# Processed outputs
PROCESSED_CSV = os.path.join(PROCESSED_DIR, "processed_data.csv")

# Model directory
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "sales_forecast_model.pkl")

# Logs
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
