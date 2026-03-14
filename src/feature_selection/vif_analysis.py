import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import get_logger
logger = get_logger("feature_selection.vif")

def calculate_vif(df: pd.DataFrame, target: str = "Sales") -> pd.DataFrame:
    numeric = df.select_dtypes(include=[np.number]).drop(columns=[target], errors="ignore").dropna(axis=1)
    from numpy.linalg import LinAlgError
    vif_data = []
    X = numeric.values
    for i in range(X.shape[1]):
        try:
            y_i = X[:, i]
            X_rest = np.delete(X, i, axis=1)
            X_rest = np.column_stack([np.ones(len(X_rest)), X_rest])
            beta = np.linalg.lstsq(X_rest, y_i, rcond=None)[0]
            y_pred = X_rest @ beta
            ss_res = np.sum((y_i - y_pred) ** 2)
            ss_tot = np.sum((y_i - y_i.mean()) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
            vif = 1 / (1 - r2) if r2 < 1 else float("inf")
        except:
            vif = float("inf")
        vif_data.append({"Feature": numeric.columns[i], "VIF": vif})
    result = pd.DataFrame(vif_data).sort_values("VIF", ascending=False).reset_index(drop=True)
    logger.info("VIF calculated for %d features — max VIF: %.1f (%s)", len(result), result["VIF"].iloc[0], result["Feature"].iloc[0])
    return result

def drop_high_vif(df: pd.DataFrame, threshold: float = 10.0, target: str = "Sales") -> pd.DataFrame:
    vif = calculate_vif(df, target)
    high = vif[vif["VIF"] > threshold]["Feature"].tolist()
    logger.info("Dropping %d features with VIF > %.1f: %s", len(high), threshold, high)
    return df.drop(columns=high, errors="ignore")
