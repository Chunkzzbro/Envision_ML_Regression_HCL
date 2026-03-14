import pandas as pd
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import get_logger

logger = get_logger("preprocessing.categorical_encoding")

STORE_TYPE_MAP = {"a": 1, "b": 2, "c": 3, "d": 4}
ASSORTMENT_MAP = {"a": 1, "b": 2, "c": 3}

def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # StateHoliday: map string values to integers
    df["StateHoliday"] = df["StateHoliday"].map({"0": 0, 0: 0, "a": 1, "b": 2, "c": 3}).fillna(0).astype(int)
    # StoreType and Assortment
    df["StoreType"] = df["StoreType"].map(STORE_TYPE_MAP).fillna(0).astype(int)
    df["Assortment"] = df["Assortment"].map(ASSORTMENT_MAP).fillna(0).astype(int)
    logger.info("Categorical encoding complete — dtypes: StateHoliday=%s, StoreType=%s, Assortment=%s",
                df["StateHoliday"].dtype, df["StoreType"].dtype, df["Assortment"].dtype)
    return df
