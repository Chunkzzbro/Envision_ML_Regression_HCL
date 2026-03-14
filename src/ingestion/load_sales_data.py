"""
Load the Rossmann training sales dataset from CSV.
"""

import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import get_logger
from utils.config import TRAIN_CSV

logger = get_logger("ingestion.load_sales_data")


def load_sales_data(path: str = TRAIN_CSV) -> pd.DataFrame:
    """Load train.csv and return a DataFrame.

    Parameters
    ----------
    path : str
        Path to the training CSV file.

    Returns
    -------
    pd.DataFrame
    """
    logger.info("Loading sales data from %s", path)

    try:
        df = pd.read_csv(path, low_memory=False)
        logger.info(
            "Sales data loaded successfully — %d rows, %d columns",
            len(df),
            len(df.columns),
        )
        return df
    except FileNotFoundError:
        logger.error("Sales data file not found: %s", path)
        raise
    except Exception as e:
        logger.error("Failed to load sales data: %s", e)
        raise


if __name__ == "__main__":
    df = load_sales_data()
    print(df.head())
    print(df.info())
