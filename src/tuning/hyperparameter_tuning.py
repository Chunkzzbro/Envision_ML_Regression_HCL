import pandas as pd
import numpy as np
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, make_scorer
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import get_logger
logger = get_logger("tuning.hyperparameter")

def rmspe(y_true, y_pred):
    mask = y_true != 0
    return np.sqrt(np.mean(((y_true[mask] - y_pred[mask]) / y_true[mask]) ** 2))

def _calc_metrics(name, y_true, y_pred):
    return {
        "model": name,
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "rmspe": float(rmspe(y_true, y_pred)),
    }

XGB_PARAM_GRID = {
    "n_estimators": [200, 300, 500],
    "max_depth": [6, 8, 10],
    "learning_rate": [0.05, 0.1, 0.15],
    "subsample": [0.7, 0.8, 0.9],
    "colsample_bytree": [0.7, 0.8, 0.9],
    "min_child_weight": [3, 5, 7],
    "reg_alpha": [0, 0.1, 0.5],
    "reg_lambda": [1, 1.5, 2],
}

LGB_PARAM_GRID = {
    "n_estimators": [200, 300, 500],
    "max_depth": [6, 8, 10],
    "learning_rate": [0.05, 0.1, 0.15],
    "num_leaves": [31, 63, 127],
    "subsample": [0.7, 0.8, 0.9],
    "colsample_bytree": [0.7, 0.8, 0.9],
    "min_child_samples": [10, 20, 30],
    "reg_alpha": [0, 0.1, 0.5],
    "reg_lambda": [1, 1.5, 2],
}

neg_rmse_scorer = make_scorer(
    lambda y, yp: -np.sqrt(mean_squared_error(y, yp)), greater_is_better=True
)

def tune_xgboost(X_train, y_train, n_iter=30, cv=3):
    logger.info("Tuning XGBoost — %d iterations, %d-fold CV", n_iter, cv)
    search = RandomizedSearchCV(
        XGBRegressor(random_state=42, n_jobs=-1, verbosity=0),
        XGB_PARAM_GRID, n_iter=n_iter, cv=cv, scoring=neg_rmse_scorer,
        random_state=42, n_jobs=-1, verbose=0,
    )
    search.fit(X_train, y_train)
    logger.info("XGBoost best params: %s", search.best_params_)
    logger.info("XGBoost best CV RMSE: %.1f", -search.best_score_)
    return search.best_estimator_, search.best_params_, -search.best_score_

def tune_lightgbm(X_train, y_train, n_iter=30, cv=3):
    logger.info("Tuning LightGBM — %d iterations, %d-fold CV", n_iter, cv)
    search = RandomizedSearchCV(
        LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1),
        LGB_PARAM_GRID, n_iter=n_iter, cv=cv, scoring=neg_rmse_scorer,
        random_state=42, n_jobs=-1, verbose=0,
    )
    search.fit(X_train, y_train)
    logger.info("LightGBM best params: %s", search.best_params_)
    logger.info("LightGBM best CV RMSE: %.1f", -search.best_score_)
    return search.best_estimator_, search.best_params_, -search.best_score_

def tune_and_evaluate(df: pd.DataFrame, target="Sales", n_iter=30, cv=3):
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    xgb_model, xgb_params, xgb_cv = tune_xgboost(X_train, y_train, n_iter, cv)
    lgb_model, lgb_params, lgb_cv = tune_lightgbm(X_train, y_train, n_iter, cv)

    xgb_metrics = _calc_metrics("XGBoost (tuned)", y_val.values, xgb_model.predict(X_val))
    lgb_metrics = _calc_metrics("LightGBM (tuned)", y_val.values, lgb_model.predict(X_val))

    logger.info("Tuned XGBoost  — RMSE=%.1f, R2=%.4f, RMSPE=%.4f", xgb_metrics["rmse"], xgb_metrics["r2"], xgb_metrics["rmspe"])
    logger.info("Tuned LightGBM — RMSE=%.1f, R2=%.4f, RMSPE=%.4f", lgb_metrics["rmse"], lgb_metrics["r2"], lgb_metrics["rmspe"])

    return {
        "xgboost": {"model": xgb_model, "params": xgb_params, "metrics": xgb_metrics},
        "lightgbm": {"model": lgb_model, "params": lgb_params, "metrics": lgb_metrics},
    }
