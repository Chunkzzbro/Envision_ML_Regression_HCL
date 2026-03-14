"""
Load the Rossmann store metadata dataset from CSV.
"""

import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import get_logger
from utils.config import STORE_CSV

logger = get_logger("ingestion.load_store_data")


def load_store_data(path: str = STORE_CSV) -> pd.DataFrame:
    """Load store.csv and return a DataFrame.

    Parameters
    ----------
    path : str
        Path to the store metadata CSV file.

    Returns
    -------
    pd.DataFrame
    """
    logger.info("Loading store metadata from %s", path)

    try:
        df = pd.read_csv(path)
        logger.info(
            "Store data loaded successfully — %d rows, %d columns",
            len(df),
            len(df.columns),
        )
        return df
    except FileNotFoundError:
        logger.error("Store data file not found: %s", path)
        raise
    except Exception as e:
        logger.error("Failed to load store data: %s", e)
        raise


if __name__ == "__main__":
    df = load_store_data()
    print(df.head())
    print(df.info())
