import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import get_logger
logger = get_logger("features.promotion")

def extract_promotion_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df["Promo2Active"] = 0
    if "PromoInterval" in df.columns and "Month" in df.columns:
        month_map = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                     7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
        df["MonthStr"] = df["Month"].map(month_map)
        df["Promo2Active"] = df.apply(
            lambda r: 1 if r["Promo2"] == 1 and isinstance(r["PromoInterval"], str)
            and r["MonthStr"] in r["PromoInterval"] else 0, axis=1)
        df.drop(columns=["MonthStr"], inplace=True)
    df["PromoCombo"] = df["Promo"] + df["Promo2Active"]
    logger.info("Promotion features extracted — Promo2Active, PromoCombo")
    return df
