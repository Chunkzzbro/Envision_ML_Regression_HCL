import pandas as pd
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import get_logger

logger = get_logger("preprocessing.closed_store_filter")

def filter_closed_stores(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df[(df["Open"] == 1) & (df["Sales"] > 0)].copy()
    removed = before - len(df)
    logger.info("Filtered closed/zero-sales stores — removed %d rows, %d remaining", removed, len(df))
    return df
