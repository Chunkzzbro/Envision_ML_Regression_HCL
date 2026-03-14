import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import get_logger
logger = get_logger("evaluation.rmse")

def compute_rmse(y_true, y_pred):
    rmse = float(np.sqrt(np.mean((np.array(y_true) - np.array(y_pred)) ** 2)))
    logger.info("RMSE = %.4f", rmse)
    return rmse
