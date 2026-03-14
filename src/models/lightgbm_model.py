import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import get_logger
logger = get_logger("models.lightgbm")

def rmspe(y_true, y_pred):
    mask = y_true != 0
    return np.sqrt(np.mean(((y_true[mask] - y_pred[mask]) / y_true[mask]) ** 2))

def train_lightgbm(df: pd.DataFrame, target: str = "Sales", test_size: float = 0.2):
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=test_size, random_state=42)
    model = LGBMRegressor(n_estimators=200, max_depth=8, learning_rate=0.1, random_state=42, n_jobs=-1, verbose=-1)
    model.fit(X_train, y_train)
    preds = model.predict(X_val)
    metrics = {
        "model": "LightGBM",
        "rmse": float(np.sqrt(mean_squared_error(y_val, preds))),
        "mae": float(mean_absolute_error(y_val, preds)),
        "r2": float(r2_score(y_val, preds)),
        "rmspe": float(rmspe(y_val.values, preds)),
    }
    logger.info("LightGBM — RMSE=%.1f, MAE=%.1f, R2=%.4f, RMSPE=%.4f",
                metrics["rmse"], metrics["mae"], metrics["r2"], metrics["rmspe"])
    return model, metrics, (X_val, y_val, preds)
