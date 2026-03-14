import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import get_logger
logger = get_logger("features.competition")

def extract_competition_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df["CompetitionOpen"] = 0
    mask = (df["CompetitionOpenSinceYear"] > 0) & (df["CompetitionOpenSinceMonth"] > 0)
    comp_date = pd.to_datetime(
        df.loc[mask, "CompetitionOpenSinceYear"].astype(int).astype(str) + "-" +
        df.loc[mask, "CompetitionOpenSinceMonth"].astype(int).astype(str) + "-01",
        errors="coerce")
    df.loc[mask, "CompetitionOpen"] = ((df.loc[mask, "Date"].dt.year - comp_date.dt.year) * 12 +
                                       (df.loc[mask, "Date"].dt.month - comp_date.dt.month)).clip(lower=0)
    df["CompetitionDistanceLog"] = np.log1p(df["CompetitionDistance"])
    logger.info("Competition features extracted — CompetitionOpen (months), CompetitionDistanceLog")
    return df
