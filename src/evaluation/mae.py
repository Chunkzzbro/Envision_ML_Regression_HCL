import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import get_logger
logger = get_logger("evaluation.mae")

def compute_mae(y_true, y_pred):
    mae = float(np.mean(np.abs(np.array(y_true) - np.array(y_pred))))
    logger.info("MAE = %.4f", mae)
    return mae
