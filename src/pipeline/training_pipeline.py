import pandas as pd
import numpy as np
import pickle
import json
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import get_logger
from utils.config import MERGED_CSV, MODEL_PATH, PROCESSED_DIR
from preprocessing.missing_value_handler import handle_missing_values
from preprocessing.closed_store_filter import filter_closed_stores
from preprocessing.categorical_encoding import encode_categoricals
from features.date_features import extract_date_features
from features.promotion_features import extract_promotion_features
from features.competition_features import extract_competition_features
from xgboost import XGBRegressor

logger = get_logger("pipeline.training")

DROP_COLS = ["Date", "Customers", "PromoInterval"]

def prepare_data(df):
    df = handle_missing_values(df)
    df = filter_closed_stores(df)
    df = encode_categoricals(df)
    df = extract_date_features(df)
    df = extract_promotion_features(df)
    df = extract_competition_features(df)
    drop = [c for c in DROP_COLS if c in df.columns]
    df = df.drop(columns=drop).select_dtypes(include=[np.number])
    return df

def run_pipeline():
    logger.info("Starting training pipeline")
    df = pd.read_csv(MERGED_CSV, low_memory=False)
    df = prepare_data(df)
    logger.info("Data prepared: %s", df.shape)

    with open(os.path.join(PROCESSED_DIR, "best_params.json")) as f:
        params = json.load(f)["xgboost"]

    X = df.drop(columns=["Sales"])
    y = df["Sales"]
    feature_names = X.columns.tolist()

    model = XGBRegressor(**params, random_state=42, verbosity=0, n_jobs=-1)
    model.fit(X, y)
    logger.info("Model trained on %d rows", len(X))

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": model, "features": feature_names}, f)
    logger.info("Model saved to %s", MODEL_PATH)
    return model, feature_names

if __name__ == "__main__":
    run_pipeline()
